"""
[검출서버 테스트] server.py — ESP32 수신 계약(esp32/src/main.cpp의 uploadDetection())과
판정 결과에 따른 web push / Database/cloud 업로드 분기, 실패 경로를 검증한다.

실제 ONNX 모델, 실제 네트워크 없이 전부 mock으로 동작해야 한다.
"""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


def _make_jpeg_bytes() -> bytes:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return buf.tobytes()


class _FakeDetector:
    def __init__(self, result: dict):
        self._result = result

    def detect(self, image_bytes: bytes) -> dict:
        return self._result


NO_PERSON_RESULT = {
    "ppe_status": "NO_PERSON", "violation": False, "violation_types": [], "detections": [],
    "annotated_image": None, "display_confidence": None, "display_bbox": None,
    "image_width": 100, "image_height": 100,
}

VIOLATION_RESULT = {
    "ppe_status": "VIOLATION", "violation": True, "violation_types": ["NO_HARDHAT"],
    "detections": [{"class_name": "NO-Hardhat", "violation_type": "NO_HARDHAT", "confidence": 0.87,
                     "bbox": {"x1": 10, "y1": 20, "x2": 60, "y2": 120}}],
    "annotated_image": b"fake-jpeg", "display_confidence": 0.87,
    "display_bbox": {"x1": 10, "y1": 20, "x2": 60, "y2": 120}, "image_width": 320, "image_height": 240,
}


def _make_client(monkeypatch, load_server, result: dict):
    """PPEDetector와 web push/cloud 업로드를 모두 mock한 TestClient를 만든다."""
    server = load_server()
    monkeypatch.setattr(server, "PPEDetector", lambda: _FakeDetector(result))

    web_calls: list[tuple[str, dict]] = []

    async def fake_push(path, payload):
        web_calls.append((path, payload))

    monkeypatch.setattr(server, "_push_to_web", fake_push)
    return TestClient(server.app), server, web_calls


# ===== 1. ESP32 수신 계약 =====
def test_health_without_model_reports_unhealthy(load_server):
    """이 테스트 환경엔 실제 best.onnx가 없으므로 모델 로드가 실패하는 게 정상 — 503을 기대한다."""
    server = load_server()
    with TestClient(server.app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unhealthy"
    assert body["health_status"] == "ERROR"


def test_receive_detection_acks_immediately(monkeypatch, load_server):
    server = load_server()
    calls = []

    async def fake_process(image_bytes, device_id, timestamp, confidence, request_id):
        calls.append({"device_id": device_id, "timestamp": timestamp, "confidence": confidence, "request_id": request_id})

    monkeypatch.setattr(server, "_process_detection", fake_process)

    with TestClient(server.app) as client:
        response = client.post(
            "/api/v1/detect",
            files={"image": ("capture.jpg", _make_jpeg_bytes(), "image/jpeg")},
            data={"device_id": "esp32-01", "timestamp": "2026-08-28T10:00:00Z", "confidence": "0.87"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["received"] is True and body["request_id"]
    assert len(calls) == 1
    assert calls[0]["device_id"] == "esp32-01"
    assert calls[0]["confidence"] == pytest.approx(0.87)


def test_receive_invalid_image_returns_400(load_server):
    server = load_server()
    with TestClient(server.app) as client:
        response = client.post(
            "/api/v1/detect",
            files={"image": ("capture.jpg", b"not a jpeg", "image/jpeg")},
            data={"device_id": "esp32-01", "timestamp": "", "confidence": "0.9"},
        )
    assert response.status_code == 400


def test_receive_empty_image_returns_400(load_server):
    server = load_server()
    with TestClient(server.app) as client:
        response = client.post(
            "/api/v1/detect",
            files={"image": ("capture.jpg", b"", "image/jpeg")},
            data={"device_id": "esp32-01", "timestamp": "", "confidence": "0.9"},
        )
    assert response.status_code == 400


def test_receive_malformed_confidence_falls_back_to_zero(monkeypatch, load_server):
    server = load_server()
    calls = []

    async def fake_process(image_bytes, device_id, timestamp, confidence, request_id):
        calls.append(confidence)

    monkeypatch.setattr(server, "_process_detection", fake_process)
    with TestClient(server.app) as client:
        response = client.post(
            "/api/v1/detect",
            files={"image": ("capture.jpg", _make_jpeg_bytes(), "image/jpeg")},
            data={"device_id": "esp32-01", "timestamp": "", "confidence": "not-a-number"},
        )
    assert response.status_code == 200
    assert calls[0] == 0.0


# ===== 2. 판정 결과에 따른 web push / cloud 업로드 분기 =====
def test_no_violation_skips_cloud_but_pushes_live_frame(monkeypatch, load_server):
    client, server, web_calls = _make_client(monkeypatch, load_server, NO_PERSON_RESULT)
    upload_calls = []

    async def fake_upload(*args, **kwargs):
        upload_calls.append(args)
        return {"image_path": "should-not-be-called"}

    monkeypatch.setattr(server, "_upload_to_cloud", fake_upload)

    with client:
        response = client.post(
            "/api/v1/detect",
            files={"image": ("capture.jpg", _make_jpeg_bytes(), "image/jpeg")},
            data={"device_id": "esp32-s3-01", "timestamp": "", "confidence": "0.6"},
        )

    assert response.status_code == 200
    assert upload_calls == []
    live_frame_calls = [p for path, p in web_calls if path == "/api/events/live-frame"]
    assert len(live_frame_calls) == 1
    assert live_frame_calls[0]["violation"] is False
    assert live_frame_calls[0]["helmet_detected"] is True  # NO_PERSON -> 안전 가드로 true 고정
    assert [p for path, p in web_calls if path == "/api/events/violation"] == []


def test_violation_pushes_web_events_and_uploads_to_cloud(monkeypatch, load_server):
    client, server, web_calls = _make_client(monkeypatch, load_server, VIOLATION_RESULT)

    async def fake_upload(*args, **kwargs):
        return {"image_path": "2026/08/28/fake.jpg", "image_url": "https://x.supabase.co/storage/v1/object/public/violations/fake.jpg"}

    monkeypatch.setattr(server, "_upload_to_cloud", fake_upload)

    with client:
        response = client.post(
            "/api/v1/detect",
            files={"image": ("capture.jpg", _make_jpeg_bytes(), "image/jpeg")},
            data={"device_id": "esp32-01", "timestamp": "", "confidence": "0.9"},
        )

    assert response.status_code == 200
    violation_calls = [p for path, p in web_calls if path == "/api/events/violation"]
    assert len(violation_calls) == 1
    assert violation_calls[0]["helmet_detected"] is False
    cloud_status_calls = [p for path, p in web_calls if path == "/api/events/cloud-status"]
    assert len(cloud_status_calls) == 1
    assert cloud_status_calls[0]["status"] == "success"


def test_violation_during_cooldown_skips_violation_push_and_cloud(monkeypatch, load_server):
    client, server, web_calls = _make_client(monkeypatch, load_server, VIOLATION_RESULT)
    server._cooldown.mark_uploaded(("esp32-01", ("NO_HARDHAT",)))
    upload_calls = []

    async def fake_upload(*args, **kwargs):
        upload_calls.append(args)
        return {"image_path": "x", "image_url": "x"}

    monkeypatch.setattr(server, "_upload_to_cloud", fake_upload)

    with client:
        response = client.post(
            "/api/v1/detect",
            files={"image": ("capture.jpg", _make_jpeg_bytes(), "image/jpeg")},
            data={"device_id": "esp32-01", "timestamp": "", "confidence": "0.9"},
        )

    assert response.status_code == 200
    assert upload_calls == []
    assert [p for path, p in web_calls if path == "/api/events/violation"] == []
    assert len([p for path, p in web_calls if path == "/api/events/live-frame"]) == 1


# ===== 3. 예외처리: 모델 로드 실패 / 추론 실패 / 이미지 읽기 실패 =====
def test_model_load_failure_does_not_crash_service(monkeypatch, load_server, caplog):
    monkeypatch.setenv("MODEL_PATH", "/nonexistent/does-not-exist.onnx")
    caplog.set_level("ERROR", logger="backend")
    server = load_server()

    with TestClient(server.app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["health_status"] == "ERROR"
    error_records = [r for r in caplog.records if r.name == "backend" and r.levelname == "ERROR"]
    assert any("모델 로드 실패" in r.getMessage() for r in error_records)
    assert any(r.exc_info is not None for r in error_records)  # traceback 보존 확인


async def _run_process_detection(server, **kwargs):
    defaults = dict(image_bytes=_make_jpeg_bytes(), device_id="esp32-01", timestamp="", esp_confidence=0.9, request_id="req-1")
    defaults.update(kwargs)
    await server._process_detection(**defaults)


def test_inference_runtime_error_is_logged_not_raised(monkeypatch, load_server, caplog):
    import asyncio

    server = load_server()

    class _FailingDetector:
        def detect(self, image_bytes: bytes) -> dict:
            raise RuntimeError("ONNX Runtime 내부 오류(시뮬레이션)")

    monkeypatch.setattr(server, "_detector", _FailingDetector())
    caplog.set_level("ERROR", logger="backend")

    asyncio.run(_run_process_detection(server))  # 예외가 위로 전파되지 않아야 한다

    error_records = [r for r in caplog.records if r.name == "backend" and r.levelname == "ERROR"]
    assert any("추론 오류" in r.getMessage() for r in error_records)
    assert any(r.exc_info is not None for r in error_records)


def test_malformed_image_inside_process_detection_is_handled(monkeypatch, load_server, caplog):
    """decode_check를 우회해도(직접 호출) ValueError가 크래시로 이어지지 않는다."""
    import asyncio

    server = load_server()

    class _RealDecodeOnlyDetector:
        def detect(self, image_bytes: bytes) -> dict:
            from detection import decode_image
            if decode_image(image_bytes) is None:
                raise ValueError("JPEG 이미지를 decode할 수 없습니다.")
            raise AssertionError("이 테스트는 decode 실패 경로만 검증한다")

    monkeypatch.setattr(server, "_detector", _RealDecodeOnlyDetector())
    caplog.set_level("WARNING", logger="backend")

    asyncio.run(_run_process_detection(server, image_bytes=b"not-a-real-jpeg"))

    assert any("잘못된 이미지" in r.getMessage() for r in caplog.records if r.name == "backend")


def test_receiver_image_read_failure_returns_400_with_traceback_logged(load_server, caplog):
    import asyncio

    from fastapi import BackgroundTasks

    server = load_server()
    caplog.set_level("ERROR", logger="backend")

    class _BrokenUploadFile:
        filename = "broken.jpg"

        async def read(self):
            raise OSError("디스크 읽기 실패(시뮬레이션)")

    async def _run():
        return await server.detect(
            background_tasks=BackgroundTasks(), image=_BrokenUploadFile(),
            device_id="esp32-01", timestamp="", confidence="0.9",
        )

    result = asyncio.run(_run())

    assert result.status_code == 400
    error_records = [r for r in caplog.records if r.name == "backend" and r.levelname == "ERROR"]
    assert any("이미지 읽기 실패" in r.getMessage() for r in error_records)
    assert any(r.exc_info is not None for r in error_records)
