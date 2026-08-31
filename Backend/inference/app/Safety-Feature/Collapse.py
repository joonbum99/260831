"""
작업자 쓰러짐 감지.

쓰러진 자세는 서 있는 자세와 달리 bbox가 세로보다 가로로 훨씬 길어진다는 점을 이용해,
사람 bbox의 가로/세로 비율(aspect ratio)만으로 이미지 한 장에서 판정한다 — 지게차 근접
감지와 달리 여러 프레임에 걸친 추적이 필요 없는, 정적인 자세 판정이기 때문이다.
PPE.py가 이미 수행한 YOLO 추론 결과(사람 bbox)를 그대로 재사용한다.

다만 허리를 굽히거나 쭈그려 앉는 동작도 순간적으로 비슷한 bbox 비율이 나올 수 있어,
같은 device_id에서 COLLAPSE_CONFIRM_COUNT회 연속으로 쓰러짐 후보가 감지되어야 확정
알람을 올린다. ESP32가 사람 감지 시 EVENT_COOLDOWN_SEC 간격으로 스냅샷을 올리는 지금
구조에서는, 이 연속 횟수가 "수 초~수십 초 동안 계속 누워 있었는가"를 뜻하게 된다.
"""
import logging
import sys
import time
from pathlib import Path

_APP_DIR = str(Path(__file__).resolve().parent.parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from config import settings

logger = logging.getLogger("inference")

VIOLATION_COLLAPSE_SUSPECTED = "COLLAPSE_SUSPECTED"


def _normalize(name: str) -> str:
    return name.strip().lower()


def _aspect_ratio(bbox: dict) -> float:
    width = max(bbox["x2"] - bbox["x1"], 1)
    height = max(bbox["y2"] - bbox["y1"], 1)
    return width / height


class CollapseDetector:
    """
    device_id별로 '쓰러짐 후보가 연속으로 감지된 횟수'를 프로세스 메모리에 추적한다.
    PPE.py의 CooldownTracker와 마찬가지로 재시작 시 초기화되는 단순 캐시다.
    """

    def __init__(self):
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._ratio_threshold = settings.COLLAPSE_ASPECT_RATIO_THRESHOLD
        self._confirm_count = settings.COLLAPSE_CONFIRM_COUNT
        self._confirm_window_sec = settings.COLLAPSE_CONFIRM_WINDOW_SEC
        self._pending: dict[str, dict] = {}

    def _register_candidate(self, device_id: str) -> int:
        now = time.time()
        state = self._pending.get(device_id)
        if state is None or (now - state["first_seen"]) > self._confirm_window_sec:
            state = {"count": 0, "first_seen": now}
        state["count"] += 1
        self._pending[device_id] = state
        return state["count"]

    def _reset(self, device_id: str) -> None:
        self._pending.pop(device_id, None)

    def evaluate(self, detections: list[dict], device_id: str) -> dict:
        """
        detections: PPEDetector.detect()["detections"]를 그대로 받는다.
        device_id: 연속 감지 횟수를 device별로 별도 추적하기 위해 필요하다.
        """
        candidates = [
            d
            for d in detections
            if _normalize(d["class_name"]) in self._person_names
            and _aspect_ratio(d["bbox"]) >= self._ratio_threshold
        ]

        if not candidates:
            self._reset(device_id)
            return {"violation": False, "violation_types": [], "candidates": [], "streak": 0}

        worst = max(candidates, key=lambda d: d["confidence"])
        streak = self._register_candidate(device_id)
        confirmed = streak >= self._confirm_count

        if confirmed:
            logger.info(
                "쓰러짐 확정(device=%s, 연속 %d회, aspect_ratio=%.2f)",
                device_id,
                streak,
                _aspect_ratio(worst["bbox"]),
            )

        return {
            "violation": confirmed,
            "violation_types": [VIOLATION_COLLAPSE_SUSPECTED] if confirmed else [],
            "candidates": candidates,
            "streak": streak,
        }
