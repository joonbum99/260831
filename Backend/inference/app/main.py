"""
YOLO ONNX 추론 서비스.

receiver로부터 JPEG 이미지를 받아 PPE 미착용 여부를 판정하고,
1. 판별마다 웹 대시보드(web/server.js)로 live-frame 이벤트를 push하고,
2. violation=true(미착용)이고 cooldown 중이 아니면 violation 이벤트를 push한 뒤
   cloud 서비스로 Supabase 업로드를 요청하고, 결과를 cloud-status 이벤트로 push한다.

web은 Supabase를 직접 조회하지 않으므로, 이 push들이 웹 화면에 반영되는 유일한 경로다.
"""
import base64
import json
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, Request, Header
from fastapi.responses import JSONResponse

from .config import settings
from . import web_client

# Safety-Feature/는 폴더명에 하이픈이 있어 일반적인 패키지 import(from .Safety-Feature import ...)가
# 불가능하므로, 해당 디렉터리를 sys.path에 추가하고 각 모듈을 이름으로 직접 import한다.
_SAFETY_FEATURE_DIR = str(Path(__file__).resolve().parent / "Safety-Feature")
if _SAFETY_FEATURE_DIR not in sys.path:
    sys.path.insert(0, _SAFETY_FEATURE_DIR)

from PPE import CooldownTracker, PPEDetector, VIOLATION_NO_HARDHAT, VIOLATION_NO_SAFETY_VEST, draw_boxes
from Danger_zone import DangerZoneDetector
from Operation import OperationZoneDetector
from Collapse import CollapseDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("inference")

_detector: Optional[PPEDetector] = None
_model_load_error: Optional[str] = None
_cooldown = CooldownTracker(settings.EVENT_COOLDOWN_SEC)
_danger_zone_detector = DangerZoneDetector()
_operation_detector = OperationZoneDetector()
_collapse_detector = CollapseDetector()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    컨테이너 기동 시 1회만 모델을 로드한다.
    best.onnx가 없어도 서비스 자체는 뜨게 하고, 실제 추론 요청 시 명확한 오류를 반환한다.
    """
    global _detector, _model_load_error
    try:
        _detector = PPEDetector()
    except Exception as exc:  # noqa: BLE001
        _model_load_error = str(exc)
        logger.error("모델 로드 실패: %s", exc)
    yield


app = FastAPI(title="PPE Detection Inference", lifespan=lifespan)


@app.get("/health")
async def health():
    if _detector is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "message": _model_load_error or "모델이 로드되지 않았습니다."},
        )
    return {"status": "healthy"}


def _to_web_bbox(bbox: Optional[dict]) -> list:
    """detector의 {x1,y1,x2,y2} bbox를 web이 기대하는 [x, y, w, h] 픽셀 좌표로 변환한다."""
    if bbox is None:
        return [0, 0, 0, 0]
    return [bbox["x1"], bbox["y1"], bbox["x2"] - bbox["x1"], bbox["y2"] - bbox["y1"]]


async def _upload_to_cloud(
    annotated_image: bytes,
    device_id: str,
    captured_at: Optional[str],
    violation_types: list[str],
    detections: list[dict],
    max_confidence: float,
) -> dict:
    """violation=true일 때만 호출되는 cloud 내부 API 연동."""
    files = {"image": ("violation.jpg", annotated_image, "image/jpeg")}
    data = {
        "device_id": device_id,
        "captured_at": captured_at or "",
        "violation_types": json.dumps(violation_types),
        "max_confidence": str(max_confidence),
        "detections": json.dumps(detections),
        "model_name": settings.MODEL_NAME,
        "model_version": settings.MODEL_VERSION,
    }
    async with httpx.AsyncClient(timeout=settings.CLOUD_TIMEOUT_SEC) as client:
        response = await client.post(
            f"{settings.CLOUD_URL}/internal/violations", data=data, files=files
        )
    response.raise_for_status()
    return response.json()


@app.post("/internal/infer")
async def infer(
    request: Request,
    x_device_id: Optional[str] = Header(default=None, alias="X-Device-ID"),
    x_captured_at: Optional[str] = Header(default=None, alias="X-Captured-At"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
    x_person_confidence: Optional[str] = Header(default=None, alias="X-Person-Confidence"),
):
    if _detector is None:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"모델 파일을 로드할 수 없습니다: {_model_load_error}",
            },
        )

    image_bytes = await request.body()
    if not image_bytes:
        return JSONResponse(
            status_code=400, content={"status": "error", "message": "빈 이미지입니다."}
        )

    device_id = x_device_id or "unknown-device"
    request_id = x_request_id or str(uuid.uuid4())
    timestamp = x_captured_at or ""

    # ESP32 FOMO 모델 자체의 사람 감지 confidence. RPi5의 YOLO가 사람을 못 찾은
    # 경우(ppe_status=NO_PERSON) live-frame에 보여줄 confidence가 없으므로 이 값으로 대체한다.
    try:
        esp_confidence = float(x_person_confidence) if x_person_confidence else 0.0
    except ValueError:
        esp_confidence = 0.0

    try:
        result = _detector.detect(image_bytes)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        logger.error("ONNX Runtime 추론 오류: %s", exc)
        return JSONResponse(
            status_code=500, content={"status": "error", "message": "추론 중 오류가 발생했습니다."}
        )

    violation_types = result["violation_types"]
    helmet_detected = VIOLATION_NO_HARDHAT not in violation_types
    vest_detected = VIOLATION_NO_SAFETY_VEST not in violation_types
    confidence = result["display_confidence"] if result["display_confidence"] is not None else esp_confidence

    # PPE.py가 이미 수행한 YOLO 추론 결과(사람/설비 bbox 포함)를 그대로 재사용해서
    # 위험구역/설비접근/쓰러짐까지 같은 이미지 한 장, 추론 한 번으로 판정한다.
    danger_result = _danger_zone_detector.evaluate(result["detections"])
    operation_result = _operation_detector.evaluate(result["detections"])
    collapse_result = _collapse_detector.evaluate(result["detections"], device_id)

    safety_alerts = (
        violation_types
        + danger_result["violation_types"]
        + operation_result["violation_types"]
        + collapse_result["violation_types"]
    )
    combined_violation = bool(safety_alerts)

    web_payload = {
        "request_id": request_id,
        "device_id": device_id,
        "timestamp": timestamp,
        "helmet_detected": helmet_detected,
        "vest_detected": vest_detected,
        "violation": combined_violation,
        "confidence": confidence,
        "bbox": _to_web_bbox(result["display_bbox"]),
        "image_base64": base64.b64encode(image_bytes).decode("ascii"),
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "image_ref": f"{device_id}-{request_id}",
        # 웹이 아직 모르는 새 필드들(추가 전용) — helmet/vest_detected 등 기존 필드의
        # 의미는 그대로 유지하면서, 위험구역/설비접근/쓰러짐 상세 정보만 덧붙인다.
        "safety_alerts": safety_alerts,
        "danger_zone_alert": danger_result["violation"],
        "operation_alert": operation_result["violation"],
        "collapse_alert": collapse_result["violation"],
    }

    # 판별마다 무조건 push — 웹의 "실시간 감지 화면"이 이걸로 갱신된다.
    await web_client.push_live_frame(web_payload)

    response: dict = {
        "event_id": request_id,
        "ppe_status": result["ppe_status"],
        "violation": combined_violation,
        "violation_types": violation_types,
        "safety_alerts": safety_alerts,
        "detections": result["detections"],
    }

    if not combined_violation:
        # ppe_status는 COMPLIANT(착용) 또는 NO_PERSON(이상없음) 둘 중 하나이고, 위험구역/설비접근/
        # 쓰러짐도 전부 정상인 경우 — Supabase/웹 이력에는 전달하지 않는다.
        response["cloud_uploaded"] = False
        response["reason"] = "no_violation"
        return response

    cooldown_key = (device_id, tuple(safety_alerts))
    if _cooldown.is_cooling_down(cooldown_key):
        # 같은 조합의 알람이 계속 이어지는 중 — live-frame으로 실시간 상태는 이미 갱신했으니
        # 새 위반 이력/토스트/Supabase 업로드는 만들지 않는다 (중복 방지).
        response["cloud_uploaded"] = False
        response["reason"] = "cooldown"
        return response

    # 새 위반 이벤트 — 토스트/이력에 추가되도록 push (live-frame과 동일 payload).
    await web_client.push_violation(web_payload)

    max_confidence = max(
        [d["confidence"] for d in result["detections"] if d["violation_type"]]
        + [i["confidence"] for i in danger_result["intrusions"]]
        + [a["person_confidence"] for a in operation_result["approaches"]]
        + [c["confidence"] for c in collapse_result["candidates"]],
        default=0.0,
    )

    # PPE 미착용으로 인한 알람이면 PPE.py가 이미 만들어둔 annotated_image를 쓰고,
    # 위험구역/설비접근/쓰러짐만으로 알람이 발생한 경우(PPE는 COMPLIANT)에는 원본 이미지에
    # 각 모듈의 판정 근거 bbox를 새로 그려서 업로드용 이미지를 만든다.
    annotated_image = result["annotated_image"]
    if annotated_image is None:
        highlight_boxes = (
            [
                {"bbox": i["bbox"], "label": f"ZONE:{i['zone_name']}", "color": (0, 140, 255)}
                for i in danger_result["intrusions"]
            ]
            + [
                {"bbox": a["person_bbox"], "label": f"NEAR:{a['machinery_class']}", "color": (0, 255, 255)}
                for a in operation_result["approaches"]
            ]
            + [{"bbox": c["bbox"], "label": "COLLAPSE", "color": (0, 0, 255)} for c in collapse_result["candidates"]]
        )
        if highlight_boxes and result.get("image") is not None:
            annotated_image = draw_boxes(result["image"], highlight_boxes)

    # cloud 저장이 실패하더라도 AI 추론 결과 자체는 response에 그대로 유지한다.
    cloud_status_payload = {
        "request_id": request_id,
        "device_id": device_id,
        "timestamp": timestamp,
    }
    try:
        cloud_result = await _upload_to_cloud(
            annotated_image,
            device_id,
            x_captured_at,
            safety_alerts,
            result["detections"],
            max_confidence,
        )
        _cooldown.mark_uploaded(cooldown_key)
        response["cloud_uploaded"] = True
        response["cloud_result"] = cloud_result
        cloud_status_payload["status"] = "success"
        cloud_status_payload["image_url"] = cloud_result.get("image_url", "")
    except httpx.RequestError as exc:
        logger.error("cloud 서비스 연결 실패: %s", exc)
        response["cloud_uploaded"] = False
        response["cloud_error"] = "cloud 서비스에 연결할 수 없습니다."
        cloud_status_payload["status"] = "failed"
        cloud_status_payload["image_url"] = ""
    except httpx.HTTPStatusError as exc:
        logger.error("cloud 서비스 오류 응답: %s", exc)
        response["cloud_uploaded"] = False
        response["cloud_error"] = "cloud 서비스가 오류를 반환했습니다."
        cloud_status_payload["status"] = "failed"
        cloud_status_payload["image_url"] = ""

    await web_client.push_cloud_status(cloud_status_payload)

    return response
