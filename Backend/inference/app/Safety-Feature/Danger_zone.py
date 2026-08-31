"""
위험구역(화학품 보관소, 고압전기실 등) 출입자 감지.

카메라(ESP32)가 고정 각도로 설치된다는 보장이 없으므로(화면 좌표를 미리 캘리브레이션해
등록하는 방식은 카메라가 흔들리거나 재설치되면 무의미해진다), 위험구역을 알리는
팻말/표지판 자체를 YOLO 모델의 별도 class로 학습시켜 매 프레임 실시간으로 인식하고,
그 팻말 bbox 주변에 안전마진(DANGER_PANEL_PROXIMITY_MARGIN_PX)을 두고 사람 bbox가
겹치면 출입(접근)으로 판정한다. 가동설비 접근을 판정하는 Operation.py와 완전히 동일한
방식이라, 카메라 각도가 바뀌어도(팻말이 프레임 안에만 잡히면) 그대로 동작한다.

PPE.py가 이미 수행한 YOLO 추론 결과(사람 bbox)를 그대로 재사용하므로, ESP32 한 대·
추론 한 번으로 이 판정까지 함께 나온다.

주의(학습 관련): 기본 탑재 모델(README 참고)에는 "화학품 보관소"/"고압전기실" 팻말을
구분하는 class가 없다. DANGER_PANEL_CLASSES에 등록한 class 이름이 실제로 모델에
있어야 동작하며, 없다면(기본값이 비어 있음) 이 기능은 비활성화된 채로 나머지 세
기능(보호구/가동설비접근/쓰러짐)만 정상 동작한다. 팻말 class 학습 방법은
Backend/README.md의 "위험구역 팻말 학습" 절을 참고한다.
"""
import logging
import sys
from pathlib import Path

_APP_DIR = str(Path(__file__).resolve().parent.parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from config import settings

logger = logging.getLogger("inference")

VIOLATION_ZONE_INTRUSION = "ZONE_INTRUSION"


def _normalize(name: str) -> str:
    return name.strip().lower()


def _expand(bbox: dict, margin: int) -> dict:
    return {
        "x1": bbox["x1"] - margin,
        "y1": bbox["y1"] - margin,
        "x2": bbox["x2"] + margin,
        "y2": bbox["y2"] + margin,
    }


def _intersects(a: dict, b: dict) -> bool:
    return a["x1"] < b["x2"] and a["x2"] > b["x1"] and a["y1"] < b["y2"] and a["y2"] > b["y1"]


class DangerZoneDetector:
    def __init__(self):
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._panel_names = {_normalize(n) for n in settings.DANGER_PANEL_CLASSES}
        self._margin = settings.DANGER_PANEL_PROXIMITY_MARGIN_PX
        if not self._panel_names:
            logger.warning(
                "DANGER_PANEL_CLASSES가 비어 있어 위험구역 출입 감지가 비활성화되어 있습니다. "
                "위험구역 팻말 class를 학습한 모델과 그 class 이름을 등록해야 동작합니다."
            )

    def evaluate(self, detections: list[dict]) -> dict:
        """
        detections: PPEDetector.detect()["detections"]를 그대로 받는다
        (Person을 포함한 전체 raw detection 목록).
        """
        persons = [d for d in detections if _normalize(d["class_name"]) in self._person_names]
        panels = [d for d in detections if _normalize(d["class_name"]) in self._panel_names]

        intrusions: list[dict] = []
        for panel in panels:
            danger_area = _expand(panel["bbox"], self._margin)
            for person in persons:
                if _intersects(danger_area, person["bbox"]):
                    intrusions.append(
                        {
                            "zone_name": panel["class_name"],
                            "confidence": person["confidence"],
                            "bbox": person["bbox"],
                        }
                    )

        violation = bool(intrusions)
        if violation:
            logger.info(
                "위험구역 출입 감지: %s", ", ".join(sorted({i["zone_name"] for i in intrusions}))
            )

        violation_types = sorted({f"{VIOLATION_ZONE_INTRUSION}:{i['zone_name']}" for i in intrusions})
        return {"violation": violation, "violation_types": violation_types, "intrusions": intrusions}
