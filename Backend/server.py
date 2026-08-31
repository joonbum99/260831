"""
[검출서버] ESP32 수신 + YOLO 추론 + 3대 알람(보호구/가동설비접근/쓰러짐) 판정을
하나의 서비스(:8000)로 처리한다. (기존 receiver:8000 + inference:8001 2단계 구조를
통합 — 내부 HTTP 홉이 사라져 더 단순하고 빠르다. ESP32가 보는 API는 그대로다.)

흐름: ESP32 POST -> 즉시 ack -> 백그라운드에서 추론+판정 -> web push(매번) ->
      violation && !cooldown 이면 -> web push(toast) + Database/cloud 업로드
"""
import base64
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import httpx
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from config import settings
from detection import (
    CollapseDetector, CooldownTracker, DangerZoneDetector, OperationZoneDetector,
    PPEDetector, VIOLATION_NO_HARDHAT, VIOLATION_NO_SAFETY_VEST, draw_boxes,
)
from Quality.exception_handler import request_with_retry
from Quality.logger import setup_logging
from Quality.performance import MemoryMonitor, RollingLatencyWindow, build_health_response

setup_logging("backend")
logger = logging.getLogger("backend")

# ===== 전역 상태: 모델/판정기/모니터링 (컨테이너 생애주기 동안 1개씩만 유지) =====
_detector: Optional[PPEDetector] = None
_model_load_error: Optional[str] = None
_cooldown = CooldownTracker(settings.EVENT_COOLDOWN_SEC, settings.COOLDOWN_TRACKER_MAX_KEYS)
_operation = OperationZoneDetector()
_collapse = CollapseDetector()
_danger_zone = DangerZoneDetector()  # 팻말 미학습 시 자동 비활성
_latency_window = RollingLatencyWindow(maxlen=50)
_memory_monitor = MemoryMonitor("backend", settings.MEMORY_CHECK_INTERVAL_SEC, settings.MEMORY_WARNING_MB)
_last_inference_at: Optional[float] = None


# ===== 1. 앱 생명주기 — 모델 로딩(1회) / 메모리 모니터 시작·정지 =====
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _detector, _model_load_error
    try:
        _detector = PPEDetector()
        logger.info("YOLO 모델 로딩 성공: %s", settings.MODEL_PATH)
    except Exception as exc:  # noqa: BLE001
        _model_load_error = str(exc)
        logger.exception("모델 로드 실패")
    _memory_monitor.start()
    yield
    await _memory_monitor.stop()
    logger.info("Application shutdown completed.")


app = FastAPI(title="Backend Detection Server", lifespan=lifespan)


# ===== 2. 헬스체크 =====
@app.get("/health")
async def health():
    extra = build_health_response(
        dependency_ok=_detector is not None, dependency_message=_model_load_error or "",
        memory_mb=_memory_monitor.last_rss_mb, memory_warning_mb=settings.MEMORY_WARNING_MB,
        latency_window=_latency_window, last_activity_at=_last_inference_at,
    )
    if _detector is None:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "message": _model_load_error or "모델 미로드", **extra})
    return {"status": "healthy", **extra}


# ===== 3. web 대시보드 push (best-effort, 실패해도 판정/저장에는 영향 없음) =====
async def _push_to_web(path: str, payload: dict) -> None:
    url = f"{settings.WEB_BASE_URL}{path}"
    try:
        async with httpx.AsyncClient(timeout=settings.WEB_TIMEOUT_SEC) as client:
            await request_with_retry(client, "POST", url, json=payload,
                                      max_attempts=settings.WEB_MAX_RETRIES, backoff_base_sec=0.2, logger=logger)
    except httpx.HTTPError as exc:
        logger.warning("웹 대시보드 알림 실패 (%s): %s", path, exc)


# ===== 4. Database/cloud 업로드 (violation일 때만) =====
async def _upload_to_cloud(image: bytes, device_id: str, captured_at, violation_types, detections, max_conf) -> dict:
    files = {"image": ("violation.jpg", image, "image/jpeg")}
    data = {
        "device_id": device_id, "captured_at": captured_at or "",
        "violation_types": json.dumps(violation_types), "max_confidence": str(max_conf),
        "detections": json.dumps(detections), "model_name": settings.MODEL_NAME, "model_version": settings.MODEL_VERSION,
    }
    async with httpx.AsyncClient(timeout=settings.CLOUD_TIMEOUT_SEC) as client:
        response = await request_with_retry(client, "POST", f"{settings.CLOUD_URL}/internal/violations", data=data, files=files,
                                             max_attempts=settings.CLOUD_MAX_RETRIES, backoff_base_sec=settings.CLOUD_RETRY_BACKOFF_BASE_SEC, logger=logger)
    return response.json()


def _to_web_bbox(bbox: Optional[dict]) -> list:
    return [0, 0, 0, 0] if bbox is None else [bbox["x1"], bbox["y1"], bbox["x2"] - bbox["x1"], bbox["y2"] - bbox["y1"]]


# ===== 5. 추론 + 3대 판정 + push/업로드 (백그라운드 실행 — ESP32 ack와 무관) =====
async def _process_detection(image_bytes: bytes, device_id: str, timestamp: str, esp_confidence: float, request_id: str) -> None:
    global _last_inference_at
    if _detector is None:
        logger.error("모델 미로드 상태로 요청 도착 (request_id=%s)", request_id)
        return

    try:
        result = _detector.detect(image_bytes)
    except ValueError:
        logger.warning("잘못된 이미지 (request_id=%s)", request_id)
        return
    except Exception:  # noqa: BLE001
        logger.exception("추론 오류 (request_id=%s)", request_id)
        return

    _last_inference_at = time.time()
    _latency_window.record(result.get("inference_ms", 0.0))

    violation_types = result["violation_types"]
    helmet_detected = VIOLATION_NO_HARDHAT not in violation_types
    vest_detected = VIOLATION_NO_SAFETY_VEST not in violation_types
    confidence = result["display_confidence"] if result["display_confidence"] is not None else esp_confidence

    danger = _danger_zone.evaluate(result["detections"])
    operation = _operation.evaluate(result["detections"])
    collapse = _collapse.evaluate(result["detections"], device_id)
    safety_alerts = violation_types + danger["violation_types"] + operation["violation_types"] + collapse["violation_types"]
    combined_violation = bool(safety_alerts)

    web_payload = {
        "request_id": request_id, "device_id": device_id, "timestamp": timestamp,
        "helmet_detected": helmet_detected, "vest_detected": vest_detected,
        "violation": combined_violation, "confidence": confidence,
        "bbox": _to_web_bbox(result["display_bbox"]),
        "image_base64": base64.b64encode(image_bytes).decode("ascii"),
        "image_width": result["image_width"], "image_height": result["image_height"],
        "image_ref": f"{device_id}-{request_id}", "safety_alerts": safety_alerts,
        "danger_zone_alert": danger["violation"], "operation_alert": operation["violation"], "collapse_alert": collapse["violation"],
    }
    await _push_to_web("/api/events/live-frame", web_payload)  # 판별마다 항상
    logger.info("판정 완료 request_id=%s ppe_status=%s violation=%s", request_id, result["ppe_status"], combined_violation)

    if not combined_violation:
        return  # 정상 — Supabase/이력 전달 없음

    cooldown_key = (device_id, tuple(safety_alerts))
    if _cooldown.is_cooling_down(cooldown_key):
        return  # 같은 알람 반복 중 — live-frame만 갱신, 중복 저장 방지

    await _push_to_web("/api/events/violation", web_payload)

    max_confidence = max(
        [d["confidence"] for d in result["detections"] if d["violation_type"]]
        + [i["confidence"] for i in danger["intrusions"]]
        + [a["person_confidence"] for a in operation["approaches"]]
        + [c["confidence"] for c in collapse["candidates"]],
        default=0.0,
    )

    annotated = result["annotated_image"]
    if annotated is None:
        boxes = (
            [{"bbox": i["bbox"], "label": f"ZONE:{i['zone_name']}", "color": (0, 140, 255)} for i in danger["intrusions"]]
            + [{"bbox": a["person_bbox"], "label": f"NEAR:{a['machinery_class']}", "color": (0, 255, 255)} for a in operation["approaches"]]
            + [{"bbox": c["bbox"], "label": "COLLAPSE", "color": (0, 0, 255)} for c in collapse["candidates"]]
        )
        if boxes and result.get("image") is not None:
            annotated = draw_boxes(result["image"], boxes)

    cloud_status = {"request_id": request_id, "device_id": device_id, "timestamp": timestamp}
    try:
        cloud_result = await _upload_to_cloud(annotated, device_id, timestamp, safety_alerts, result["detections"], max_confidence)
        _cooldown.mark_uploaded(cooldown_key)
        cloud_status["status"] = "success"
        cloud_status["image_url"] = cloud_result.get("image_url", "")
    except httpx.RequestError:
        logger.exception("cloud 서비스 연결 실패 (재시도 %d회 소진)", settings.CLOUD_MAX_RETRIES)
        cloud_status["status"], cloud_status["image_url"] = "failed", ""
    except httpx.HTTPStatusError:
        logger.exception("cloud 서비스 오류 응답 (재시도 %d회 소진)", settings.CLOUD_MAX_RETRIES)
        cloud_status["status"], cloud_status["image_url"] = "failed", ""

    await _push_to_web("/api/events/cloud-status", cloud_status)


# ===== 6. ESP32 수신 엔드포인트 (계약 고정 — esp32/src/main.cpp의 uploadDetection() 참고) =====
def _decode_check(image_bytes: bytes) -> bool:
    if not image_bytes:
        return False
    return cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR) is not None


@app.post("/api/v1/detect")
async def detect(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...), device_id: str = Form(...),
    timestamp: str = Form(""), confidence: str = Form("0"),
):
    """multipart/form-data: image(JPEG) + device_id + timestamp + confidence."""
    try:
        image_bytes = await image.read()
    except Exception:  # noqa: BLE001
        logger.exception("이미지 읽기 실패")
        return JSONResponse(status_code=400, content={"status": "error", "message": "요청 본문을 읽는 중 오류가 발생했습니다."})

    if not image_bytes:
        return JSONResponse(status_code=400, content={"status": "error", "message": "빈 이미지입니다."})
    if not _decode_check(image_bytes):
        return JSONResponse(status_code=400, content={"status": "error", "message": "JPEG로 decode할 수 없는 이미지입니다."})

    try:
        person_confidence = float(confidence)
    except ValueError:
        person_confidence = 0.0

    device_id = device_id or settings.DEFAULT_DEVICE_ID
    request_id = str(uuid.uuid4())
    logger.info("Image received from %s (request_id=%s, %d bytes)", device_id, request_id, len(image_bytes))

    background_tasks.add_task(_process_detection, image_bytes, device_id, timestamp, person_confidence, request_id)

    # ESP32는 request_id만 로그로 남긴다 — 실제 판정은 웹 대시보드가 push로 실시간 수신.
    return {"received": True, "request_id": request_id}
