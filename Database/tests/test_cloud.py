"""
Supabase 업로드 payload 생성 테스트 (cloud/app/main.py).

violation 판정 로직(inference) 테스트는 Backend/tests/test_inference.py를 참고한다
(inference와 cloud가 각각 Backend/, Database/ 폴더로 분리되면서 테스트도 함께 분리했다).

실제 Supabase key 없이 Mock만으로 동작해야 한다.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

CLOUD_ROOT = Path(__file__).resolve().parents[1] / "cloud"


def _reset_app_cache():
    for name in list(sys.modules):
        if name == "app" or name.startswith("app."):
            del sys.modules[name]


def _load_cloud_main():
    sys.path.insert(0, str(CLOUD_ROOT))
    _reset_app_cache()
    import app.main as cloud_main

    return cloud_main


def _make_jpeg_bytes() -> bytes:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    success, buffer = cv2.imencode(".jpg", image)
    assert success
    return buffer.tobytes()


def test_cloud_service_builds_payload_and_returns_image_path(monkeypatch):
    cloud_main = _load_cloud_main()

    captured = {}

    def fake_upload_violation(image_bytes: bytes, record: dict) -> dict:
        captured["image_bytes"] = image_bytes
        captured["record"] = record
        return {
            "image_path": "2026/08/28/fake-uuid.jpg",
            "image_url": "https://example.supabase.co/storage/v1/object/public/violations/2026/08/28/fake-uuid.jpg",
        }

    monkeypatch.setattr(cloud_main._uploader, "upload_violation", fake_upload_violation)

    with TestClient(cloud_main.app) as client:
        response = client.post(
            "/internal/violations",
            files={"image": ("violation.jpg", _make_jpeg_bytes(), "image/jpeg")},
            data={
                "device_id": "esp32-s3-01",
                "captured_at": "2026-08-28T10:00:00Z",
                "violation_types": json.dumps(["NO_HARDHAT"]),
                "max_confidence": "0.87",
                "detections": json.dumps(
                    [
                        {
                            "class_name": "NO-Hardhat",
                            "violation_type": "NO_HARDHAT",
                            "confidence": 0.87,
                            "bbox": {"x1": 1, "y1": 2, "x2": 3, "y2": 4},
                        }
                    ]
                ),
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["image_path"] == "2026/08/28/fake-uuid.jpg"
    assert body["image_url"].startswith("https://")

    record = captured["record"]
    assert record["device_id"] == "esp32-s3-01"
    assert record["violation_types"] == ["NO_HARDHAT"]
    assert record["max_confidence"] == pytest.approx(0.87)
    assert record["detections"][0]["class_name"] == "NO-Hardhat"
