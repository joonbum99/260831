"""
[검출조건] 학습모델(YOLOv8 ONNX) 로딩 + 전처리/후처리 + 3대 알람 판정 로직 전체.

하나의 YOLO 추론 결과(사람/설비 bbox)를 4개 판정 모듈이 공유한다 — ESP32 한 대,
추론 한 번으로 전부 처리한다. 위험구역(DangerZoneDetector)은 팻말 class를 별도
학습해야 동작하며, 기본값(DANGER_PANEL_CLASSES 미설정)에서는 비활성 상태다.
"""
import ast
import logging
import time
from typing import NamedTuple, Optional

import cv2
import numpy as np
import onnxruntime as ort

from config import settings
from Quality.performance import TTLBoundedDict

logger = logging.getLogger("backend")

VIOLATION_NO_HARDHAT = "NO_HARDHAT"
VIOLATION_NO_SAFETY_VEST = "NO_SAFETY_VEST"
VIOLATION_MACHINERY_PROXIMITY = "MACHINERY_PROXIMITY"
VIOLATION_COLLAPSE_SUSPECTED = "COLLAPSE_SUSPECTED"
VIOLATION_ZONE_INTRUSION = "ZONE_INTRUSION"

STATUS_COMPLIANT = "COMPLIANT"   # 착용: 사람 감지 + 보호구 모두 착용
STATUS_VIOLATION = "VIOLATION"   # 미착용: 사람 감지 + 하나 이상 미착용
STATUS_NO_PERSON = "NO_PERSON"   # 이상없음: 사람 자체가 감지되지 않음


def _normalize(name: str) -> str:
    return name.strip().lower()


# ===== 1. 학습모델 — YOLO ONNX 로딩/추론 =====
class YoloOnnxModel:
    """best.onnx 로딩 + raw inference. class 이름은 ONNX metadata에서만 읽는다(하드코딩 금지)."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.class_names: dict[int, str] = {}
        try:
            self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"ONNX 모델을 로드할 수 없습니다 ({model_path}): {exc}") from exc
        self.input_name = self.session.get_inputs()[0].name
        self.class_names = self._extract_class_names()
        logger.info("Model loaded: %s (classes=%s)", model_path, self.class_names)

    def _extract_class_names(self) -> dict[int, str]:
        try:
            names_raw = self.session.get_modelmeta().custom_metadata_map.get("names")
            if not names_raw:
                logger.warning("ONNX metadata에 class 이름(names)이 없습니다.")
                return {}
            return {int(k): str(v) for k, v in ast.literal_eval(names_raw).items()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("ONNX metadata class 파싱 실패: %s", exc)
            return {}

    def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: input_tensor})[0]


# ===== 2. 전처리/후처리 — JPEG -> 텐서, raw output -> bbox =====
class Letterbox(NamedTuple):
    ratio: float
    pad_x: float
    pad_y: float


class Detection(NamedTuple):
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    """JPEG bytes -> BGR numpy 배열. 실패 시 None."""
    return cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)


def _letterbox_resize(image: np.ndarray, target_size: int) -> tuple[np.ndarray, Letterbox]:
    """비율 유지 리사이즈 + 회색(114) 패딩 (YOLO 표준 letterbox)."""
    h, w = image.shape[:2]
    ratio = min(target_size / h, target_size / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = target_size - new_w, target_size - new_h
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, Letterbox(ratio=ratio, pad_x=left, pad_y=top)


def preprocess(image: np.ndarray, target_size: int) -> tuple[np.ndarray, Letterbox]:
    """BGR 이미지 -> 모델 입력 텐서(NCHW, float32, 0~1)."""
    padded, lb = _letterbox_resize(image, target_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = np.expand_dims(rgb.transpose(2, 0, 1), axis=0)
    return np.ascontiguousarray(nchw), lb


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return xyxy


def _parse_raw_output(raw_output: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ultralytics ONNX 출력 (1, 4+num_classes, num_boxes) 파싱 -> (xywh, class_id, confidence)."""
    output = raw_output[0] if raw_output.ndim == 3 else raw_output
    if output.shape[0] < output.shape[1]:
        output = output.T
    boxes_xywh, class_scores = output[:, 0:4], output[:, 4:]
    class_id = np.argmax(class_scores, axis=1)
    confidence = class_scores[np.arange(len(class_scores)), class_id]
    return boxes_xywh, class_id, confidence


def postprocess(raw_output, letterbox: Letterbox, orig_shape, conf_threshold, iou_threshold) -> list[Detection]:
    """confidence threshold + NMS + 원본 좌표 복원."""
    boxes_xywh, class_ids, confidences = _parse_raw_output(raw_output)
    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []
    boxes_xywh, class_ids, confidences = boxes_xywh[mask], class_ids[mask], confidences[mask]
    boxes_xyxy = _xywh_to_xyxy(boxes_xywh)

    nms_boxes = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes_xyxy]
    indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), conf_threshold, iou_threshold)
    if len(indices) == 0:
        return []

    orig_h, orig_w = orig_shape
    detections: list[Detection] = []
    for i in np.array(indices).flatten():
        x1, y1, x2, y2 = boxes_xyxy[i]
        x1 = float(np.clip((x1 - letterbox.pad_x) / letterbox.ratio, 0, orig_w))
        y1 = float(np.clip((y1 - letterbox.pad_y) / letterbox.ratio, 0, orig_h))
        x2 = float(np.clip((x2 - letterbox.pad_x) / letterbox.ratio, 0, orig_w))
        y2 = float(np.clip((y2 - letterbox.pad_y) / letterbox.ratio, 0, orig_h))
        detections.append(Detection(int(class_ids[i]), float(confidences[i]), x1, y1, x2, y2))
    return detections


def draw_boxes(image: np.ndarray, boxes: list[dict]) -> bytes:
    """공용 bbox 오버레이 (알람 이미지용). boxes: [{"bbox","label","color"}]."""
    annotated = image.copy()
    for box in boxes:
        b, color, label = box["bbox"], box.get("color", (0, 0, 255)), box.get("label", "")
        cv2.rectangle(annotated, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, 2)
        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ly = max(b["y1"], th + 8)
            cv2.rectangle(annotated, (b["x1"], ly - th - 8), (b["x1"] + tw + 4, ly), color, -1)
            cv2.putText(annotated, label, (b["x1"] + 2, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", annotated)
    if not ok:
        raise RuntimeError("알람 이미지 인코딩 실패")
    return buf.tobytes()


# ===== 3. 보호구(PPE) 미착용 판정 — 메인 기능 1 =====
def determine_status(has_person: bool, violation_types: set[str]) -> str:
    if not has_person:
        return STATUS_NO_PERSON
    return STATUS_VIOLATION if violation_types else STATUS_COMPLIANT


class PPEDetector:
    """YOLO 추론 + 보호구 판정. detections에는 사람/설비 등 전체 class를 담아 다른 기능이 재사용한다."""

    def __init__(self):
        self.model = YoloOnnxModel(settings.MODEL_PATH)
        self._no_helmet = {_normalize(n) for n in settings.NO_HELMET_CLASSES}
        self._no_vest = {_normalize(n) for n in settings.NO_VEST_CLASSES}
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}

    def _classify(self, class_name: str) -> Optional[str]:
        n = _normalize(class_name)
        if n in self._no_helmet:
            return VIOLATION_NO_HARDHAT
        if n in self._no_vest:
            return VIOLATION_NO_SAFETY_VEST
        return None

    def _is_person(self, class_name: str) -> bool:
        return _normalize(class_name) in self._person_names

    def detect(self, image_bytes: bytes) -> dict:
        image = decode_image(image_bytes)
        if image is None:
            raise ValueError("JPEG 이미지를 decode할 수 없습니다.")

        tensor, lb = preprocess(image, settings.INPUT_SIZE)
        start = time.perf_counter()
        raw = self.model.infer(tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000
        raw_dets = postprocess(raw, lb, image.shape[:2], settings.CONFIDENCE_THRESHOLD, settings.IOU_THRESHOLD)
        logger.info("Inference time: %.0f ms, detections: %d", elapsed_ms, len(raw_dets))

        detections, violation_types, has_person = [], set(), False
        best_violation, best_person = None, None
        for det in raw_dets:
            class_name = self.model.class_names.get(det.class_id, f"class_{det.class_id}")
            violation_type = self._classify(class_name)
            is_person = self._is_person(class_name)
            has_person = has_person or is_person
            d = {
                "class_name": class_name, "violation_type": violation_type,
                "confidence": round(det.confidence, 4),
                "bbox": {"x1": round(det.x1), "y1": round(det.y1), "x2": round(det.x2), "y2": round(det.y2)},
            }
            detections.append(d)
            if violation_type:
                violation_types.add(violation_type)
                if best_violation is None or d["confidence"] > best_violation["confidence"]:
                    best_violation = d
            if is_person and (best_person is None or d["confidence"] > best_person["confidence"]):
                best_person = d

        status = determine_status(has_person, violation_types)
        violation = status == STATUS_VIOLATION
        annotated = self._draw_violation_boxes(image, detections) if violation else None
        rep = best_violation if status == STATUS_VIOLATION else best_person

        h, w = image.shape[:2]
        return {
            "ppe_status": status, "violation": violation, "violation_types": sorted(violation_types),
            "detections": detections, "annotated_image": annotated,
            "display_confidence": rep["confidence"] if rep else None,
            "display_bbox": rep["bbox"] if rep else None,
            "image_width": w, "image_height": h, "image": image, "inference_ms": elapsed_ms,
        }

    @staticmethod
    def _draw_violation_boxes(image: np.ndarray, detections: list[dict]) -> bytes:
        boxes = [{"bbox": d["bbox"], "label": f"{d['class_name'].upper()} {d['confidence']:.2f}", "color": (0, 0, 255)}
                 for d in detections if d["violation_type"] is not None]
        return draw_boxes(image, boxes)


class CooldownTracker:
    """device+violation 조합별 재업로드 쿨다운. TTLBoundedDict로 무한 증가를 막는다."""

    def __init__(self, cooldown_sec: float, max_keys: int = 1000):
        self._cooldown_sec = cooldown_sec
        self._store = TTLBoundedDict(max_size=max_keys, ttl_sec=max(cooldown_sec * 20, 300))

    def is_cooling_down(self, key: tuple) -> bool:
        last = self._store.get(key)
        return last is not None and (time.time() - last) < self._cooldown_sec

    def mark_uploaded(self, key: tuple) -> None:
        self._store.set(key, time.time())


# ===== 4. 가동설비 접근 판정 — 메인 기능 2 =====
def _expand(bbox: dict, margin: int) -> dict:
    return {"x1": bbox["x1"] - margin, "y1": bbox["y1"] - margin, "x2": bbox["x2"] + margin, "y2": bbox["y2"] + margin}


def _intersects(a: dict, b: dict) -> bool:
    return a["x1"] < b["x2"] and a["x2"] > b["x1"] and a["y1"] < b["y2"] and a["y2"] > b["y1"]


class OperationZoneDetector:
    """설비(machinery/vehicle) bbox 주변 마진에 사람이 겹치면 접근으로 판정. 좌표 계산이라 카메라 각도 무관."""

    def __init__(self):
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._machinery_names = {_normalize(n) for n in settings.MACHINERY_CLASSES}
        self._margin = settings.MACHINERY_PROXIMITY_MARGIN_PX

    def evaluate(self, detections: list[dict], machinery_operating: bool = True) -> dict:
        if not machinery_operating:
            return {"violation": False, "violation_types": [], "approaches": []}
        persons = [d for d in detections if _normalize(d["class_name"]) in self._person_names]
        machines = [d for d in detections if _normalize(d["class_name"]) in self._machinery_names]

        approaches = []
        for m in machines:
            area = _expand(m["bbox"], self._margin)
            for p in persons:
                if _intersects(area, p["bbox"]):
                    approaches.append({"machinery_class": m["class_name"], "person_confidence": p["confidence"],
                                        "person_bbox": p["bbox"], "machinery_bbox": m["bbox"]})
        violation = bool(approaches)
        if violation:
            logger.info("가동설비 접근 감지: %d건", len(approaches))
        types = sorted({f"{VIOLATION_MACHINERY_PROXIMITY}:{a['machinery_class']}" for a in approaches})
        return {"violation": violation, "violation_types": types, "approaches": approaches}


# ===== 5. 쓰러짐 판정 — 메인 기능 3 =====
def _aspect_ratio(bbox: dict) -> float:
    return max(bbox["x2"] - bbox["x1"], 1) / max(bbox["y2"] - bbox["y1"], 1)


class CollapseDetector:
    """사람 bbox 가로/세로 비율로 쓰러짐 후보 판정, N회 연속 감지돼야 확정(오탐 방지)."""

    def __init__(self):
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._ratio_threshold = settings.COLLAPSE_ASPECT_RATIO_THRESHOLD
        self._confirm_count = settings.COLLAPSE_CONFIRM_COUNT
        self._confirm_window_sec = settings.COLLAPSE_CONFIRM_WINDOW_SEC
        self._pending = TTLBoundedDict(max_size=settings.COLLAPSE_MAX_TRACKED_DEVICES, ttl_sec=self._confirm_window_sec * 5)

    def _register(self, device_id: str) -> int:
        now = time.time()
        state = self._pending.get(device_id)
        if state is None or (now - state["first_seen"]) > self._confirm_window_sec:
            state = {"count": 0, "first_seen": now}
        state["count"] += 1
        self._pending.set(device_id, state)
        return state["count"]

    def evaluate(self, detections: list[dict], device_id: str) -> dict:
        candidates = [d for d in detections if _normalize(d["class_name"]) in self._person_names
                      and _aspect_ratio(d["bbox"]) >= self._ratio_threshold]
        if not candidates:
            self._pending.pop(device_id, None)
            return {"violation": False, "violation_types": [], "candidates": [], "streak": 0}

        streak = self._register(device_id)
        confirmed = streak >= self._confirm_count
        if confirmed:
            logger.info("쓰러짐 확정(device=%s, 연속 %d회)", device_id, streak)
        return {"violation": confirmed, "violation_types": [VIOLATION_COLLAPSE_SUSPECTED] if confirmed else [],
                "candidates": candidates, "streak": streak}


# ===== 6. 위험구역 출입 판정 — 보류 기능 (팻말 class 학습 전까지 기본 비활성) =====
class DangerZoneDetector:
    """DANGER_PANEL_CLASSES가 비어있으면(기본값) 비활성. 학습 후 class 이름만 등록하면 동작."""

    def __init__(self):
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._panel_names = {_normalize(n) for n in settings.DANGER_PANEL_CLASSES}
        self._margin = settings.DANGER_PANEL_PROXIMITY_MARGIN_PX
        if not self._panel_names:
            logger.warning("DANGER_PANEL_CLASSES가 비어 있어 위험구역 감지가 비활성화되어 있습니다.")

    def evaluate(self, detections: list[dict]) -> dict:
        persons = [d for d in detections if _normalize(d["class_name"]) in self._person_names]
        panels = [d for d in detections if _normalize(d["class_name"]) in self._panel_names]

        intrusions = []
        for panel in panels:
            area = _expand(panel["bbox"], self._margin)
            for p in persons:
                if _intersects(area, p["bbox"]):
                    intrusions.append({"zone_name": panel["class_name"], "confidence": p["confidence"], "bbox": p["bbox"]})
        violation = bool(intrusions)
        types = sorted({f"{VIOLATION_ZONE_INTRUSION}:{i['zone_name']}" for i in intrusions})
        return {"violation": violation, "violation_types": types, "intrusions": intrusions}
