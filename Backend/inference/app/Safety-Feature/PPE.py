"""
PPE(안전모/안전조끼) 미착용 판정 핵심 로직.

YOLO 모델의 detection 결과로부터 사람(Person)이 감지되었는지를 먼저 확인하고,
- 사람이 감지되지 않으면: "이상없음" (판정 자체를 하지 않음 — 방치된 안전모/조끼 물체로 오판정 방지)
- 사람이 감지됐고 안전모/안전조끼를 모두 착용: "착용"
- 사람이 감지됐지만 하나라도 미착용: "미착용" (이 경우만 Supabase로 전달됨)

이 파일은 Safety-Feature 폴더의 나머지 세 모듈(Danger_zone/Operation/Collapse)과
같은 YOLO 추론 결과(raw detections)를 공유해서 쓸 수 있도록, detect()가 반환하는
"detections"에 PPE와 무관한 class(사람/설비 등)도 전부 포함시킨다 — ESP32 한 대가
찍은 이미지 한 장, 추론 한 번으로 네 가지 안전 기능을 모두 판정하기 위함이다.
"""
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Safety-Feature는 하이픈이 포함돼 있어 `from .. import`로 패키지 취급할 수 없으므로,
# app/ 디렉터리를 sys.path에 직접 추가해 config/postprocess/yolo_onnx를 가져온다.
_APP_DIR = str(Path(__file__).resolve().parent.parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from config import settings
from postprocess import decode_image, preprocess, postprocess
from yolo_onnx import YoloOnnxModel

logger = logging.getLogger("inference")

VIOLATION_NO_HARDHAT = "NO_HARDHAT"
VIOLATION_NO_SAFETY_VEST = "NO_SAFETY_VEST"

# PPE 판정 3단계 상태값 (violation bool과 별개로, 사람 미감지 상황을 구분하기 위해 존재)
STATUS_COMPLIANT = "COMPLIANT"  # 착용: 사람 감지 + 안전모/조끼 모두 착용
STATUS_VIOLATION = "VIOLATION"  # 미착용: 사람 감지 + 하나 이상 미착용 -> Supabase 전달 대상
STATUS_NO_PERSON = "NO_PERSON"  # 이상없음: 사람 자체가 감지되지 않음


def _normalize(name: str) -> str:
    """class 이름 비교를 위해 소문자 + trim 처리한다."""
    return name.strip().lower()


def determine_status(has_person: bool, violation_types: set[str]) -> str:
    """
    사람 감지 여부와 미착용 class 집합만으로 3단계 상태를 결정하는 순수 함수.
    ONNX 모델 없이도 판정 로직만 독립적으로 테스트할 수 있도록 분리했다.
    """
    if not has_person:
        return STATUS_NO_PERSON
    if violation_types:
        return STATUS_VIOLATION
    return STATUS_COMPLIANT


def draw_boxes(image: np.ndarray, boxes: list[dict]) -> bytes:
    """
    공용 bbox 오버레이 함수. Safety-Feature의 다른 모듈(Danger_zone/Operation/Collapse)도
    자신만의 알람 이미지를 만들 때 이 함수를 그대로 재사용한다.

    boxes 각 항목: {"bbox": {x1,y1,x2,y2}, "label": str, "color": (B,G,R)}
    """
    annotated = image.copy()
    for box in boxes:
        bbox = box["bbox"]
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        color = box.get("color", (0, 0, 255))
        label = box.get("label", "")

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        if label:
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = max(y1, text_h + 8)
            cv2.rectangle(
                annotated,
                (x1, label_y - text_h - 8),
                (x1 + text_w + 4, label_y),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 2, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

    success, buffer = cv2.imencode(".jpg", annotated)
    if not success:
        raise RuntimeError("알람 이미지 인코딩에 실패했습니다.")
    return buffer.tobytes()


class PPEDetector:
    def __init__(self):
        self.model = YoloOnnxModel(settings.MODEL_PATH)
        self._no_helmet_names = {_normalize(n) for n in settings.NO_HELMET_CLASSES}
        self._no_vest_names = {_normalize(n) for n in settings.NO_VEST_CLASSES}
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._warn_if_no_explicit_violation_classes()
        self._warn_if_no_person_class()

    def _warn_if_no_explicit_violation_classes(self) -> None:
        """
        모델에 Person/Hardhat/Safety Vest 같은 '착용' class만 있고
        명시적인 미착용 class가 없다면, class 부재만으로 미착용을 단정하지 않도록 경고한다.
        """
        model_names = {_normalize(n) for n in self.model.class_names.values()}
        has_no_helmet = bool(model_names & self._no_helmet_names)
        has_no_vest = bool(model_names & self._no_vest_names)
        if not has_no_helmet and not has_no_vest:
            logger.warning(
                "현재 모델에는 명시적인 미착용 class가 없어 "
                "추가 PPE-person association 로직 또는 미착용 class 학습 모델이 필요합니다."
            )

    def _warn_if_no_person_class(self) -> None:
        """PERSON_CLASSES가 모델의 실제 class와 하나도 매칭되지 않으면 항상 '이상없음'으로만 판정된다."""
        model_names = {_normalize(n) for n in self.model.class_names.values()}
        if not (model_names & self._person_names):
            logger.warning(
                "현재 모델에는 PERSON_CLASSES(%s)와 일치하는 class가 없어 "
                "사람 감지를 전제로 하는 미착용 판정이 항상 '이상없음'으로만 나올 수 있습니다.",
                sorted(self._person_names),
            )

    def _classify(self, class_name: str) -> Optional[str]:
        normalized = _normalize(class_name)
        if normalized in self._no_helmet_names:
            return VIOLATION_NO_HARDHAT
        if normalized in self._no_vest_names:
            return VIOLATION_NO_SAFETY_VEST
        return None

    def _is_person(self, class_name: str) -> bool:
        return _normalize(class_name) in self._person_names

    def detect(self, image_bytes: bytes) -> dict:
        image = decode_image(image_bytes)
        if image is None:
            raise ValueError("JPEG 이미지를 decode할 수 없습니다.")

        input_tensor, letterbox = preprocess(image, settings.INPUT_SIZE)

        start = time.perf_counter()
        raw_output = self.model.infer(input_tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("Inference time: %.0f ms", elapsed_ms)

        raw_detections = postprocess(
            raw_output,
            letterbox,
            orig_shape=image.shape[:2],
            conf_threshold=settings.CONFIDENCE_THRESHOLD,
            iou_threshold=settings.IOU_THRESHOLD,
        )
        logger.info("Detection count: %d", len(raw_detections))

        detections: list[dict] = []
        violation_types: set[str] = set()
        has_person = False
        best_violation_det: Optional[dict] = None
        best_person_det: Optional[dict] = None

        for det in raw_detections:
            class_name = self.model.class_names.get(det.class_id, f"class_{det.class_id}")
            violation_type = self._classify(class_name)
            is_person = self._is_person(class_name)
            if is_person:
                has_person = True

            det_dict = {
                "class_name": class_name,
                "violation_type": violation_type,
                "confidence": round(det.confidence, 4),
                "bbox": {
                    "x1": round(det.x1),
                    "y1": round(det.y1),
                    "x2": round(det.x2),
                    "y2": round(det.y2),
                },
            }
            detections.append(det_dict)

            if violation_type:
                violation_types.add(violation_type)
                if best_violation_det is None or det_dict["confidence"] > best_violation_det["confidence"]:
                    best_violation_det = det_dict
            if is_person and (best_person_det is None or det_dict["confidence"] > best_person_det["confidence"]):
                best_person_det = det_dict

        status = determine_status(has_person, violation_types)
        violation = status == STATUS_VIOLATION

        if status == STATUS_VIOLATION:
            logger.info("미착용(VIOLATION): %s", ", ".join(sorted(violation_types)))
        elif status == STATUS_COMPLIANT:
            logger.info("착용(COMPLIANT): 사람 감지됨, 안전모/안전조끼 모두 착용")
        else:
            logger.info("이상없음(NO_PERSON): 사람이 감지되지 않음")

        annotated_image: Optional[bytes] = None
        if violation:
            annotated_image = self._draw_violation_boxes(image, detections)

        # 웹 대시보드로 relay할 대표 confidence/bbox 하나를 고른다.
        # VIOLATION이면 미착용 detection 중 최고 confidence, COMPLIANT면 사람 detection 중 최고
        # confidence를 사용한다. NO_PERSON은 근거로 삼을 detection이 없으므로 None
        # (호출부가 ESP32 자체의 사람 감지 confidence로 대체해야 함).
        representative = best_violation_det if status == STATUS_VIOLATION else best_person_det
        display_confidence = representative["confidence"] if representative else None
        display_bbox = representative["bbox"] if representative else None

        image_height, image_width = image.shape[:2]

        return {
            "ppe_status": status,
            "violation": violation,
            "violation_types": sorted(violation_types),
            "detections": detections,
            "annotated_image": annotated_image,
            "display_confidence": display_confidence,
            "display_bbox": display_bbox,
            "image_width": image_width,
            "image_height": image_height,
            # 위험구역/설비접근/쓰러짐 알람 전용 이미지를 다시 decode하지 않고 그릴 수 있도록
            # 원본 디코딩 이미지도 함께 반환한다 (JSON 응답에는 포함시키지 않음).
            "image": image,
        }

    @staticmethod
    def _draw_violation_boxes(image: np.ndarray, detections: list[dict]) -> bytes:
        """미착용으로 판정된 detection에 한해 bbox와 class/confidence 라벨을 그린다."""
        boxes = [
            {
                "bbox": det["bbox"],
                "label": f"{det['class_name'].upper()} {det['confidence']:.2f}",
                "color": (0, 0, 255),
            }
            for det in detections
            if det["violation_type"] is not None
        ]
        return draw_boxes(image, boxes)


class CooldownTracker:
    """
    device_id + violation_types 조합 기준으로 cooldown 시간 내 재업로드를 막는다.
    프로세스 메모리 내에서만 유지되는 단순 캐시이다 (재시작 시 초기화됨).
    """

    def __init__(self, cooldown_sec: float):
        self._cooldown_sec = cooldown_sec
        self._last_upload_at: dict[tuple, float] = {}

    def is_cooling_down(self, key: tuple) -> bool:
        last = self._last_upload_at.get(key)
        if last is None:
            return False
        return (time.time() - last) < self._cooldown_sec

    def mark_uploaded(self, key: tuple) -> None:
        self._last_upload_at[key] = time.time()
