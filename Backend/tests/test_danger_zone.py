"""
DangerZoneDetector 단위 테스트.

카메라 각도가 고정되지 않는다는 전제로, 폴리곤 좌표 대신 위험구역 팻말 class를
매 프레임 인식해 사람 bbox와의 근접도로 판정하는 로직(Safety-Feature/Danger_zone.py)을
검증한다. 실제 ONNX 모델 없이 합성 detection 목록만으로 동작해야 한다.
"""
import sys
from pathlib import Path

import pytest

SAFETY_FEATURE_ROOT = Path(__file__).resolve().parents[1] / "inference" / "app" / "Safety-Feature"


def _load_danger_zone_module():
    sys.path.insert(0, str(SAFETY_FEATURE_ROOT))
    sys.modules.pop("Danger_zone", None)
    sys.modules.pop("config", None)
    import Danger_zone as danger_zone

    return danger_zone


def _bbox(x1, y1, x2, y2):
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


@pytest.fixture
def danger_zone_module(monkeypatch):
    module = _load_danger_zone_module()
    monkeypatch.setattr(module.settings, "PERSON_CLASSES", ["person"])
    monkeypatch.setattr(module.settings, "DANGER_PANEL_CLASSES", ["chemical_panel", "electric_panel"])
    monkeypatch.setattr(module.settings, "DANGER_PANEL_PROXIMITY_MARGIN_PX", 20)
    return module


def test_person_overlapping_panel_margin_is_intrusion(danger_zone_module):
    detector = danger_zone_module.DangerZoneDetector()
    detections = [
        {"class_name": "chemical_panel", "confidence": 0.9, "bbox": _bbox(100, 100, 150, 150)},
        # 팻말 bbox(100~150)에서 마진 20을 확장한 80~170 범위와 겹치는 사람
        {"class_name": "person", "confidence": 0.8, "bbox": _bbox(160, 120, 200, 220)},
    ]

    result = detector.evaluate(detections)

    assert result["violation"] is True
    assert result["violation_types"] == ["ZONE_INTRUSION:chemical_panel"]
    assert len(result["intrusions"]) == 1
    assert result["intrusions"][0]["confidence"] == pytest.approx(0.8)


def test_person_far_from_panel_is_not_intrusion(danger_zone_module):
    detector = danger_zone_module.DangerZoneDetector()
    detections = [
        {"class_name": "electric_panel", "confidence": 0.9, "bbox": _bbox(0, 0, 50, 50)},
        {"class_name": "person", "confidence": 0.8, "bbox": _bbox(500, 500, 550, 600)},
    ]

    result = detector.evaluate(detections)

    assert result["violation"] is False
    assert result["violation_types"] == []
    assert result["intrusions"] == []


def test_no_panel_classes_configured_never_triggers(danger_zone_module):
    danger_zone_module.settings.DANGER_PANEL_CLASSES = []
    detector = danger_zone_module.DangerZoneDetector()
    detections = [
        {"class_name": "person", "confidence": 0.9, "bbox": _bbox(0, 0, 50, 50)},
    ]

    result = detector.evaluate(detections)

    assert result["violation"] is False
    assert result["intrusions"] == []
