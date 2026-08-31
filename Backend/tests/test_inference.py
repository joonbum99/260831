"""
- violation 판정 로직 (inference/app/Safety-Feature/PPE.py) 테스트
- 정상 이미지는 cloud로 전송되지 않는지 테스트 (inference/app/main.py)

Supabase 업로드 payload 생성 테스트는 Database/tests/test_cloud.py를 참고한다
(cloud 서비스가 Database/ 폴더로 분리되면서 테스트도 함께 분리했다).

실제 ONNX 모델 없이 Mock만으로 동작해야 한다.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

INFERENCE_ROOT = Path(__file__).resolve().parents[1] / "inference"
SAFETY_FEATURE_ROOT = INFERENCE_ROOT / "app" / "Safety-Feature"


def _reset_app_cache():
    for name in list(sys.modules):
        if name == "app" or name.startswith("app."):
            del sys.modules[name]


def _load_inference_detector():
    # PPE.py는 폴더명(Safety-Feature)이 하이픈을 포함해 패키지로 import할 수 없으므로,
    # 그 디렉터리를 sys.path에 직접 추가해 모듈 이름(PPE)으로 import한다.
    sys.path.insert(0, str(SAFETY_FEATURE_ROOT))
    sys.modules.pop("PPE", None)
    import PPE as detector

    return detector


def _load_inference_main():
    sys.path.insert(0, str(INFERENCE_ROOT))
    _reset_app_cache()
    import app.main as inference_main

    return inference_main


def _make_jpeg_bytes() -> bytes:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    success, buffer = cv2.imencode(".jpg", image)
    assert success
    return buffer.tobytes()


# ---------------------------------------------------------------------------
# 1. violation 판정 테스트 (실제 ONNX 모델 없이 class 매핑 로직만 검증)
# ---------------------------------------------------------------------------
def test_violation_classification():
    detector_module = _load_inference_detector()

    # PPEDetector.__init__은 실제 ONNX 모델 로드를 시도하므로,
    # class 매핑 로직만 검증하기 위해 __init__을 거치지 않고 인스턴스를 만든다.
    detector = object.__new__(detector_module.PPEDetector)
    detector._no_helmet_names = {"no-hardhat"}
    detector._no_vest_names = {"no-safety vest"}
    detector._person_names = {"person"}

    assert detector._classify("NO-Hardhat") == detector_module.VIOLATION_NO_HARDHAT
    assert detector._classify("NO-Safety Vest") == detector_module.VIOLATION_NO_SAFETY_VEST
    assert detector._classify("Hardhat") is None
    assert detector._classify("Person") is None
    assert detector._is_person("Person") is True
    assert detector._is_person("Hardhat") is False


def test_determine_status_requires_person_for_violation():
    """
    사람(person)이 감지되지 않으면 미착용 class가 잡혀도 'NO_PERSON'(이상없음)이어야 하고,
    Supabase 업로드 대상인 'VIOLATION'은 사람이 감지된 경우에만 나와야 한다.
    """
    determine_status = _load_inference_detector().determine_status

    # 사람 없이 방치된 안전모 물체만 미착용 class로 잡힌 경우 -> 이상없음 (오탐 방지)
    assert determine_status(has_person=False, violation_types={"NO_HARDHAT"}) == "NO_PERSON"
    # 사람도 없고 미착용도 없는 경우 -> 이상없음
    assert determine_status(has_person=False, violation_types=set()) == "NO_PERSON"
    # 사람 감지 + 미착용 -> 미착용(Supabase 전달 대상)
    assert determine_status(has_person=True, violation_types={"NO_HARDHAT"}) == "VIOLATION"
    # 사람 감지 + 미착용 없음 -> 착용
    assert determine_status(has_person=True, violation_types=set()) == "COMPLIANT"


# ---------------------------------------------------------------------------
# 2. 정상/미착용 판정에 따른 웹 push + cloud 업로드 분기 테스트
#    (web도 cloud도 실제로 호출하지 않고 web_client/_upload_to_cloud를 monkeypatch)
# ---------------------------------------------------------------------------
class _FakeDetector:
    def __init__(self, result: dict):
        self._result = result

    def detect(self, image_bytes: bytes) -> dict:
        return self._result


NO_PERSON_RESULT = {
    "ppe_status": "NO_PERSON",
    "violation": False,
    "violation_types": [],
    "detections": [],
    "annotated_image": None,
    "display_confidence": None,
    "display_bbox": None,
    "image_width": 100,
    "image_height": 100,
}

VIOLATION_RESULT = {
    "ppe_status": "VIOLATION",
    "violation": True,
    "violation_types": ["NO_HARDHAT"],
    "detections": [
        {
            "class_name": "NO-Hardhat",
            "violation_type": "NO_HARDHAT",
            "confidence": 0.87,
            "bbox": {"x1": 10, "y1": 20, "x2": 60, "y2": 120},
        }
    ],
    "annotated_image": b"fake-annotated-jpeg-bytes",
    "display_confidence": 0.87,
    "display_bbox": {"x1": 10, "y1": 20, "x2": 60, "y2": 120},
    "image_width": 320,
    "image_height": 240,
}


def _make_inference_client(monkeypatch, result: dict):
    """PPEDetector와 web_client의 push 함수를 모두 mock한 inference TestClient를 만든다."""
    inference_main = _load_inference_main()
    monkeypatch.setattr(inference_main, "PPEDetector", lambda: _FakeDetector(result))

    web_calls = {"live_frame": [], "violation": [], "cloud_status": []}

    async def fake_live_frame(payload):
        web_calls["live_frame"].append(payload)

    async def fake_violation(payload):
        web_calls["violation"].append(payload)

    async def fake_cloud_status(payload):
        web_calls["cloud_status"].append(payload)

    monkeypatch.setattr(inference_main.web_client, "push_live_frame", fake_live_frame)
    monkeypatch.setattr(inference_main.web_client, "push_violation", fake_violation)
    monkeypatch.setattr(inference_main.web_client, "push_cloud_status", fake_cloud_status)

    client = TestClient(inference_main.app)
    return client, inference_main, web_calls


def test_no_violation_skips_cloud_upload_but_still_pushes_live_frame(monkeypatch):
    client, inference_main, web_calls = _make_inference_client(monkeypatch, NO_PERSON_RESULT)

    upload_calls = []

    async def fake_upload(*args, **kwargs):
        upload_calls.append((args, kwargs))
        return {"image_path": "should-not-be-called"}

    monkeypatch.setattr(inference_main, "_upload_to_cloud", fake_upload)

    with client:
        response = client.post(
            "/internal/infer",
            content=_make_jpeg_bytes(),
            headers={"X-Device-ID": "esp32-s3-01", "X-Person-Confidence": "0.6"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["ppe_status"] == "NO_PERSON"
    assert body["violation"] is False
    assert body["cloud_uploaded"] is False
    assert body["reason"] == "no_violation"
    assert upload_calls == []  # cloud 업로드 함수가 호출되지 않아야 한다.

    # 사람이 없어도 live-frame은 push된다 (실시간 화면 갱신용) — 단, 안전 가드로
    # helmet/vest_detected=true, violation=false, confidence는 ESP32 값(0.6)으로 대체되어야 한다.
    assert len(web_calls["live_frame"]) == 1
    live_payload = web_calls["live_frame"][0]
    assert live_payload["violation"] is False
    assert live_payload["helmet_detected"] is True
    assert live_payload["vest_detected"] is True
    assert live_payload["confidence"] == pytest.approx(0.6)
    assert live_payload["bbox"] == [0, 0, 0, 0]
    assert web_calls["violation"] == []
    assert web_calls["cloud_status"] == []


def test_violation_pushes_web_events_and_uploads_to_cloud(monkeypatch):
    client, inference_main, web_calls = _make_inference_client(monkeypatch, VIOLATION_RESULT)

    async def fake_upload(*args, **kwargs):
        return {"image_path": "2026/08/28/fake.jpg", "image_url": "https://x.supabase.co/storage/v1/object/public/violations/2026/08/28/fake.jpg"}

    monkeypatch.setattr(inference_main, "_upload_to_cloud", fake_upload)

    with client:
        response = client.post(
            "/internal/infer",
            content=_make_jpeg_bytes(),
            headers={"X-Device-ID": "esp32-01", "X-Request-ID": "req-123"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["violation"] is True
    assert body["cloud_uploaded"] is True

    assert len(web_calls["live_frame"]) == 1
    assert len(web_calls["violation"]) == 1
    violation_payload = web_calls["violation"][0]
    assert violation_payload["request_id"] == "req-123"
    assert violation_payload["helmet_detected"] is False  # NO_HARDHAT was detected
    assert violation_payload["vest_detected"] is True
    assert violation_payload["confidence"] == pytest.approx(0.87)
    assert violation_payload["bbox"] == [10, 20, 50, 100]  # x1,y1,x2-x1,y2-y1

    assert len(web_calls["cloud_status"]) == 1
    cloud_status = web_calls["cloud_status"][0]
    assert cloud_status["request_id"] == "req-123"
    assert cloud_status["status"] == "success"
    assert "violations" in cloud_status["image_url"]


def test_violation_during_cooldown_skips_violation_push_and_cloud(monkeypatch):
    """같은 device+violation 조합이 cooldown 중이면 live-frame만 push하고 나머지는 생략한다."""
    client, inference_main, web_calls = _make_inference_client(monkeypatch, VIOLATION_RESULT)
    inference_main._cooldown.mark_uploaded(("esp32-01", ("NO_HARDHAT",)))

    upload_calls = []

    async def fake_upload(*args, **kwargs):
        upload_calls.append(args)
        return {"image_path": "x", "image_url": "x"}

    monkeypatch.setattr(inference_main, "_upload_to_cloud", fake_upload)

    with client:
        response = client.post(
            "/internal/infer",
            content=_make_jpeg_bytes(),
            headers={"X-Device-ID": "esp32-01"},
        )

    assert response.status_code == 200
    assert response.json()["reason"] == "cooldown"
    assert len(web_calls["live_frame"]) == 1
    assert web_calls["violation"] == []
    assert web_calls["cloud_status"] == []
    assert upload_calls == []
