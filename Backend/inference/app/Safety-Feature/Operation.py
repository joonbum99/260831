"""
가동 중인 설비(machinery/vehicle)에 접근하는 인원 감지.

기본 탑재 모델(README 참고)에 이미 machinery/vehicle class가 있지만 PPE 판정에는
쓰이지 않고 무시되던 것을, 이 모듈에서 사람 bbox와의 거리 계산에 사용한다. PPE.py가
이미 수행한 YOLO 추론 결과를 그대로 재사용하므로 추가 추론이나 별도 카메라가 필요 없다.

설비 bbox 주변에 안전마진(MACHINERY_PROXIMITY_MARGIN_PX)을 두고, 그 영역에 사람
bbox가 겹치면 접근으로 판정한다.

주의(가동 여부 판단 관련): 이미지 한 장만으로는 화면에 보이는 설비가 실제로 가동 중인지
정지 상태인지 구분할 수 없다. 그래서 기본 동작은 "설비가 화면에 보이면 가동 중으로
간주"한다. 추후 PLC 신호/진동 센서 등으로 실제 가동 상태를 알 수 있게 되면
evaluate()의 machinery_operating 인자로 그 값을 넘겨 정지 중인 설비 근처는
오탐하지 않도록 확장할 수 있다.
"""
import logging
import sys
from pathlib import Path

_APP_DIR = str(Path(__file__).resolve().parent.parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from config import settings

logger = logging.getLogger("inference")

VIOLATION_MACHINERY_PROXIMITY = "MACHINERY_PROXIMITY"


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


class OperationZoneDetector:
    def __init__(self):
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._machinery_names = {_normalize(n) for n in settings.MACHINERY_CLASSES}
        self._margin = settings.MACHINERY_PROXIMITY_MARGIN_PX

    def evaluate(self, detections: list[dict], machinery_operating: bool = True) -> dict:
        """
        detections: PPEDetector.detect()["detections"]를 그대로 받는다.
        machinery_operating: 외부 가동 신호가 있을 때만 False로 넘기면 접근 판정을 건너뛴다.
        """
        if not machinery_operating:
            return {"violation": False, "violation_types": [], "approaches": []}

        persons = [d for d in detections if _normalize(d["class_name"]) in self._person_names]
        machines = [d for d in detections if _normalize(d["class_name"]) in self._machinery_names]

        approaches: list[dict] = []
        for machine in machines:
            danger_area = _expand(machine["bbox"], self._margin)
            for person in persons:
                if _intersects(danger_area, person["bbox"]):
                    approaches.append(
                        {
                            "machinery_class": machine["class_name"],
                            "person_confidence": person["confidence"],
                            "person_bbox": person["bbox"],
                            "machinery_bbox": machine["bbox"],
                        }
                    )

        violation = bool(approaches)
        if violation:
            logger.info("가동설비 접근 감지: %d건", len(approaches))

        violation_types = sorted(
            {f"{VIOLATION_MACHINERY_PROXIMITY}:{a['machinery_class']}" for a in approaches}
        )
        return {"violation": violation, "violation_types": violation_types, "approaches": approaches}
