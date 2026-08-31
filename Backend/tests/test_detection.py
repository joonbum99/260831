"""
[검출조건 테스트] detection.py 전체 — 전처리/후처리, 보호구/가동설비접근/쓰러짐/
위험구역 4개 판정 로직을 실제 ONNX 모델 없이 합성 데이터로 검증한다.
"""
import numpy as np
import pytest


def _bbox(x1, y1, x2, y2):
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _make_raw_output(boxes):
    """boxes: [(cx,cy,w,h,[class_scores]), ...] -> Ultralytics 스타일 (1,4+C,N) 배열."""
    num_classes, num_boxes = len(boxes[0][4]), len(boxes)
    out = np.zeros((4 + num_classes, num_boxes), dtype=np.float32)
    for i, (cx, cy, w, h, scores) in enumerate(boxes):
        out[0, i], out[1, i], out[2, i], out[3, i] = cx, cy, w, h
        out[4:, i] = scores
    return out[np.newaxis, ...]


# ===== 1. 전처리/후처리 =====
def test_postprocess_filters_low_confidence(load_detection):
    d = load_detection()
    boxes = [(100, 100, 50, 50, [0.10, 0.05]), (200, 200, 60, 80, [0.05, 0.90])] * 5  # 채널(6) < box(10)
    raw = _make_raw_output(boxes)
    lb = d.Letterbox(ratio=1.0, pad_x=0, pad_y=0)

    dets = d.postprocess(raw, lb, orig_shape=(480, 640), conf_threshold=0.4, iou_threshold=0.45)

    assert len(dets) >= 1
    assert all(det.confidence >= 0.4 and det.class_id == 1 for det in dets)


def test_letterbox_and_preprocess_shapes(load_detection):
    d = load_detection()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    resized, lb = d._letterbox_resize(image, target_size=640)
    assert resized.shape == (640, 640, 3)
    assert lb.ratio == pytest.approx(1.0)

    tensor, _ = d.preprocess(image, target_size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor.max() <= 1.0


def test_decode_image_invalid_bytes_returns_none(load_detection):
    assert load_detection().decode_image(b"not an image") is None


# ===== 2. 보호구(PPE) 판정 =====
def test_ppe_classify_and_status(load_detection):
    d = load_detection()
    detector = object.__new__(d.PPEDetector)  # __init__은 실제 ONNX 로드를 시도하므로 우회
    detector._no_helmet = {"no-hardhat"}
    detector._no_vest = {"no-safety vest"}
    detector._person_names = {"person"}

    assert detector._classify("NO-Hardhat") == d.VIOLATION_NO_HARDHAT
    assert detector._classify("Hardhat") is None
    assert detector._is_person("Person") is True

    assert d.determine_status(has_person=False, violation_types={"NO_HARDHAT"}) == "NO_PERSON"  # 오탐 방지
    assert d.determine_status(has_person=True, violation_types={"NO_HARDHAT"}) == "VIOLATION"
    assert d.determine_status(has_person=True, violation_types=set()) == "COMPLIANT"


# ===== 3. 가동설비 접근 판정 =====
@pytest.mark.parametrize("person_bbox, expect", [
    (_bbox(160, 120, 200, 220), True),   # 설비(100~150)+마진20=80~170과 겹침
    (_bbox(500, 500, 550, 600), False),  # 멀리 떨어짐
    (_bbox(171, 120, 220, 220), False),  # 마진 경계 바로 바깥
])
def test_operation_detector_proximity(monkeypatch, load_detection, person_bbox, expect):
    d = load_detection()
    monkeypatch.setattr(d.settings, "PERSON_CLASSES", ["person"])
    monkeypatch.setattr(d.settings, "MACHINERY_CLASSES", ["machinery"])
    monkeypatch.setattr(d.settings, "MACHINERY_PROXIMITY_MARGIN_PX", 20)

    detector = d.OperationZoneDetector()
    detections = [
        {"class_name": "machinery", "confidence": 0.9, "bbox": _bbox(100, 100, 150, 150)},
        {"class_name": "person", "confidence": 0.8, "bbox": person_bbox},
    ]
    result = detector.evaluate(detections)
    assert result["violation"] is expect
    assert (result["violation_types"] == ["MACHINERY_PROXIMITY:machinery"]) is expect


def test_operation_detector_skips_when_not_operating(monkeypatch, load_detection):
    d = load_detection()
    monkeypatch.setattr(d.settings, "PERSON_CLASSES", ["person"])
    monkeypatch.setattr(d.settings, "MACHINERY_CLASSES", ["machinery"])
    monkeypatch.setattr(d.settings, "MACHINERY_PROXIMITY_MARGIN_PX", 20)
    detector = d.OperationZoneDetector()
    detections = [
        {"class_name": "machinery", "confidence": 0.9, "bbox": _bbox(100, 100, 150, 150)},
        {"class_name": "person", "confidence": 0.8, "bbox": _bbox(105, 105, 145, 145)},
    ]
    result = detector.evaluate(detections, machinery_operating=False)
    assert result["violation"] is False


# ===== 4. 쓰러짐 판정 (TTLBoundedDict 기반 연속-횟수 추적) =====
@pytest.mark.parametrize("confirm_count, frames, expect", [(2, 1, False), (2, 2, True), (3, 2, False), (3, 3, True)])
def test_collapse_requires_consecutive_candidates(monkeypatch, load_detection, confirm_count, frames, expect):
    d = load_detection()
    monkeypatch.setattr(d.settings, "PERSON_CLASSES", ["person"])
    monkeypatch.setattr(d.settings, "COLLAPSE_ASPECT_RATIO_THRESHOLD", 1.4)
    monkeypatch.setattr(d.settings, "COLLAPSE_CONFIRM_COUNT", confirm_count)
    monkeypatch.setattr(d.settings, "COLLAPSE_CONFIRM_WINDOW_SEC", 30)
    monkeypatch.setattr(d.settings, "COLLAPSE_MAX_TRACKED_DEVICES", 200)

    detector = d.CollapseDetector()
    fallen = [{"class_name": "person", "confidence": 0.85, "bbox": _bbox(0, 0, 200, 100)}]  # 비율 2.0
    result = None
    for _ in range(frames):
        result = detector.evaluate(fallen, device_id="esp32-01")

    assert result["violation"] is expect
    assert (result["violation_types"] == ["COLLAPSE_SUSPECTED"]) is expect


def test_collapse_resets_streak_when_candidate_disappears(monkeypatch, load_detection):
    d = load_detection()
    monkeypatch.setattr(d.settings, "PERSON_CLASSES", ["person"])
    monkeypatch.setattr(d.settings, "COLLAPSE_ASPECT_RATIO_THRESHOLD", 1.4)
    monkeypatch.setattr(d.settings, "COLLAPSE_CONFIRM_COUNT", 2)
    monkeypatch.setattr(d.settings, "COLLAPSE_CONFIRM_WINDOW_SEC", 30)
    monkeypatch.setattr(d.settings, "COLLAPSE_MAX_TRACKED_DEVICES", 200)
    detector = d.CollapseDetector()
    fallen = [{"class_name": "person", "confidence": 0.8, "bbox": _bbox(0, 0, 200, 100)}]
    standing = [{"class_name": "person", "confidence": 0.8, "bbox": _bbox(0, 0, 60, 200)}]  # 비율 0.3

    assert detector.evaluate(fallen, "esp32-01")["streak"] == 1
    recovered = detector.evaluate(standing, "esp32-01")
    assert recovered["streak"] == 0  # 정상 자세로 리셋

    again = detector.evaluate(fallen, "esp32-01")
    assert again["streak"] == 1  # 리셋 후 다시 1부터


def test_collapse_tracks_devices_independently(monkeypatch, load_detection):
    d = load_detection()
    monkeypatch.setattr(d.settings, "PERSON_CLASSES", ["person"])
    monkeypatch.setattr(d.settings, "COLLAPSE_ASPECT_RATIO_THRESHOLD", 1.4)
    monkeypatch.setattr(d.settings, "COLLAPSE_CONFIRM_COUNT", 2)
    monkeypatch.setattr(d.settings, "COLLAPSE_CONFIRM_WINDOW_SEC", 30)
    monkeypatch.setattr(d.settings, "COLLAPSE_MAX_TRACKED_DEVICES", 200)
    detector = d.CollapseDetector()
    fallen = [{"class_name": "person", "confidence": 0.8, "bbox": _bbox(0, 0, 200, 100)}]

    assert detector.evaluate(fallen, "esp32-A")["streak"] == 1
    assert detector.evaluate(fallen, "esp32-B")["streak"] == 1  # A와 무관하게 1부터
    assert detector.evaluate(fallen, "esp32-A")["violation"] is True  # A는 2번째라 확정


# ===== 5. 위험구역 판정 (보류 기능, class 등록 시에만 동작) =====
def test_danger_zone_intrusion_and_far_and_disabled(monkeypatch, load_detection):
    d = load_detection()
    monkeypatch.setattr(d.settings, "PERSON_CLASSES", ["person"])
    monkeypatch.setattr(d.settings, "DANGER_PANEL_CLASSES", ["chemical_panel"])
    monkeypatch.setattr(d.settings, "DANGER_PANEL_PROXIMITY_MARGIN_PX", 20)

    detector = d.DangerZoneDetector()
    intrusion = detector.evaluate([
        {"class_name": "chemical_panel", "confidence": 0.9, "bbox": _bbox(100, 100, 150, 150)},
        {"class_name": "person", "confidence": 0.8, "bbox": _bbox(160, 120, 200, 220)},
    ])
    assert intrusion["violation"] is True
    assert intrusion["violation_types"] == ["ZONE_INTRUSION:chemical_panel"]

    far = detector.evaluate([
        {"class_name": "chemical_panel", "confidence": 0.9, "bbox": _bbox(0, 0, 50, 50)},
        {"class_name": "person", "confidence": 0.8, "bbox": _bbox(500, 500, 550, 600)},
    ])
    assert far["violation"] is False

    monkeypatch.setattr(d.settings, "DANGER_PANEL_CLASSES", [])  # 기본값(비활성) 재현
    disabled = d.DangerZoneDetector()
    assert disabled.evaluate([{"class_name": "person", "confidence": 0.9, "bbox": _bbox(0, 0, 50, 50)}])["violation"] is False
