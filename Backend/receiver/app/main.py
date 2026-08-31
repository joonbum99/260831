"""
Raspberry Pi HTTP Receiver.

ESP32-S3(esp32/src/main.cpp)로부터 사람 감지 프레임을 받아 inference 서비스로 전달한다.

ESP32는 응답을 최대 8초(HTTP_TIMEOUT_MS)만 기다리고, 그 안에 2xx가 안 오면 재시도한다
(esp32/include/config.h.example의 HTTP_TIMEOUT_MS/HTTP_MAX_RETRIES 참고). YOLO 추론 +
Supabase 업로드 + 웹 push까지 합치면 8초를 넘길 수 있으므로, 이 엔드포인트는 요청을 받자마자
즉시 ack만 반환하고 실제 처리는 백그라운드 태스크로 넘긴다 (rpi5/INTEGRATION.md의 권장 방식).
"""
import logging
import uuid

import cv2
import httpx
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from .config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("receiver")

app = FastAPI(title="PPE Detection Receiver")


def _decode_check(image_bytes: bytes) -> bool:
    """OpenCV로 decode 가능한 JPEG인지 확인한다 (실제 픽셀 디코딩은 inference에서 다시 수행)."""
    if not image_bytes:
        return False
    np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img is not None


async def _forward_to_inference(
    image_bytes: bytes, device_id: str, timestamp: str, confidence: float, request_id: str
) -> None:
    """
    ack를 이미 보낸 뒤 백그라운드에서 실행된다 — 여기서 실패해도 ESP32에는 아무 영향이
    없으므로(재전송 대상 아님) 로그만 남기고 조용히 끝낸다.
    """
    url = f"{settings.INFERENCE_URL}/internal/infer"
    headers = {
        "Content-Type": "image/jpeg",
        "X-Device-ID": device_id,
        "X-Captured-At": timestamp,
        "X-Request-ID": request_id,
        "X-Person-Confidence": str(confidence),
    }
    try:
        async with httpx.AsyncClient(timeout=settings.INFERENCE_TIMEOUT_SEC) as client:
            response = await client.post(url, content=image_bytes, headers=headers)
        response.raise_for_status()
        logger.info("Inference forwarded, request_id=%s -> %s", request_id, response.json().get("ppe_status"))
    except httpx.RequestError as exc:
        logger.error("inference 서비스 연결 실패 (request_id=%s): %s", request_id, exc)
    except httpx.HTTPStatusError as exc:
        logger.error("inference 서비스 오류 응답 (request_id=%s): %s", request_id, exc)


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/v1/detect")
async def detect(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    device_id: str = Form(...),
    timestamp: str = Form(""),
    confidence: str = Form("0"),
):
    """
    ESP32가 보내는 multipart/form-data: image(JPEG) + device_id + timestamp + confidence.
    (esp32/src/main.cpp의 uploadDetection() 참고 — 필드명이 정확히 일치해야 한다.)
    """
    try:
        image_bytes = await image.read()
    except Exception as exc:  # noqa: BLE001
        logger.error("이미지 읽기 실패: %s", exc)
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "요청 본문을 읽는 중 오류가 발생했습니다."},
        )

    if not image_bytes:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "빈 이미지입니다."},
        )

    if not _decode_check(image_bytes):
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "JPEG로 decode할 수 없는 이미지입니다."},
        )

    try:
        person_confidence = float(confidence)
    except ValueError:
        person_confidence = 0.0

    device_id = device_id or settings.DEFAULT_DEVICE_ID
    request_id = str(uuid.uuid4())

    logger.info("Image received from %s (request_id=%s)", device_id, request_id)
    logger.info("Image size: %d bytes", len(image_bytes))

    background_tasks.add_task(
        _forward_to_inference, image_bytes, device_id, timestamp, person_confidence, request_id
    )

    # ESP32는 이 응답의 request_id만 파싱해서 로그로 남긴다 (없어도 실패 처리하진 않음) —
    # 실제 판정 결과는 웹 대시보드가 inference의 push로 실시간으로 받는다.
    return {"received": True, "request_id": request_id}
