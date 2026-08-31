"""
receiver 서비스 테스트.

esp32/src/main.cpp의 uploadDetection()이 실제로 보내는 형식(multipart: image/device_id/
timestamp/confidence)을 그대로 검증한다. inference 호출은 백그라운드 태스크이므로
`_forward_to_inference`를 monkeypatch로 대체해 실제 네트워크 호출 없이 테스트한다.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

RECEIVER_ROOT = Path(__file__).resolve().parents[1] / "receiver"


def _load_receiver_app():
    """
    receiver/inference/cloud가 모두 'app' 이라는 동일한 패키지 이름을 쓰기 때문에,
    다른 테스트 파일이 먼저 import한 'app' 캐시와 충돌하지 않도록 매번 초기화한다.
    """
    sys.path.insert(0, str(RECEIVER_ROOT))
    for name in list(sys.modules):
        if name == "app" or name.startswith("app."):
            del sys.modules[name]
    import app.main as receiver_main

    return receiver_main


receiver_main = _load_receiver_app()


def _make_jpeg_bytes() -> bytes:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    success, buffer = cv2.imencode(".jpg", image)
    assert success
    return buffer.tobytes()


@pytest.fixture
def client(monkeypatch):
    calls = []

    async def fake_forward(image_bytes, device_id, timestamp, confidence, request_id):
        calls.append(
            {
                "device_id": device_id,
                "timestamp": timestamp,
                "confidence": confidence,
                "request_id": request_id,
            }
        )

    monkeypatch.setattr(receiver_main, "_forward_to_inference", fake_forward)
    test_client = TestClient(receiver_main.app)
    test_client.calls = calls  # 테스트에서 백그라운드 호출 여부를 확인하기 위한 훅
    return test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_receive_detection_acks_immediately(client):
    """ESP32가 보내는 정확한 형식: multipart의 image/device_id/timestamp/confidence 필드."""
    jpeg_bytes = _make_jpeg_bytes()
    response = client.post(
        "/api/v1/detect",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={
            "device_id": "esp32-01",
            "timestamp": "2026-08-28T10:00:00Z",
            "confidence": "0.87",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["received"] is True
    assert "request_id" in body and body["request_id"]

    # 백그라운드 태스크(TestClient가 응답 전에 동기적으로 실행함)가 올바른 인자로 호출됐는지 확인.
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["device_id"] == "esp32-01"
    assert call["timestamp"] == "2026-08-28T10:00:00Z"
    assert call["confidence"] == pytest.approx(0.87)
    assert call["request_id"] == body["request_id"]


def test_receive_invalid_image_returns_400(client):
    response = client.post(
        "/api/v1/detect",
        files={"image": ("capture.jpg", b"this is not a jpeg image", "image/jpeg")},
        data={"device_id": "esp32-01", "timestamp": "2026-08-28T10:00:00Z", "confidence": "0.9"},
    )
    assert response.status_code == 400
    assert client.calls == []  # 잘못된 이미지는 백그라운드로 넘기지 않는다.


def test_receive_empty_image_returns_400(client):
    response = client.post(
        "/api/v1/detect",
        files={"image": ("capture.jpg", b"", "image/jpeg")},
        data={"device_id": "esp32-01", "timestamp": "2026-08-28T10:00:00Z", "confidence": "0.9"},
    )
    assert response.status_code == 400


def test_receive_malformed_confidence_falls_back_to_zero(client):
    """confidence 필드가 숫자가 아니어도 요청 자체는 실패하지 않아야 한다."""
    jpeg_bytes = _make_jpeg_bytes()
    response = client.post(
        "/api/v1/detect",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={"device_id": "esp32-01", "timestamp": "2026-08-28T10:00:00Z", "confidence": "not-a-number"},
    )
    assert response.status_code == 200
    assert client.calls[0]["confidence"] == 0.0
