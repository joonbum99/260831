"""
위험구역(화학품 보관소, 고압전기실 등) 출입자 감지.

카메라(ESP32)가 고정 설치된다는 전제 하에, 화면 픽셀 좌표 기준 폴리곤으로 위험구역을
미리 등록해두고(DANGER_ZONES_JSON), 사람의 발 위치(bbox 하단 중앙 = 지면 접촉 지점)가
그 폴리곤 안에 들어오면 출입으로 판정한다. PPE.py가 이미 수행한 YOLO 추론 결과(사람
bbox)를 그대로 재사용하므로, ESP32 한 대·추론 한 번으로 이 판정까지 함께 나온다.

주의(표지판 인식 관련): 현재 학습된 모델(README 참고, Hardhat/Person/machinery/vehicle 등
10종)에는 "화학품 보관소"/"고압전기실" 표지판을 구분하는 class가 없다. 표지판을 실제로
인식하려면 해당 표지판 class를 추가 학습한 모델이 필요하며, 그 전까지는 카메라별로
위험구역 폴리곤 좌표를 한 번 수동 캘리브레이션해서 등록하는 방식으로 동작한다.
"""
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

_APP_DIR = str(Path(__file__).resolve().parent.parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from config import settings

logger = logging.getLogger("inference")

VIOLATION_ZONE_INTRUSION = "ZONE_INTRUSION"


def _normalize(name: str) -> str:
    return name.strip().lower()


def _foot_point(bbox: dict) -> tuple[float, float]:
    """사람 bbox 하단 중앙을 발 위치로 사용한다 (서 있든 쓰러져 있든 지면과 맞닿는 지점에 가장 가깝다)."""
    return ((bbox["x1"] + bbox["x2"]) / 2, bbox["y2"])


class DangerZoneDetector:
    def __init__(self):
        self._person_names = {_normalize(n) for n in settings.PERSON_CLASSES}
        self._zones = self._load_zones()
        if not self._zones:
            logger.warning(
                "DANGER_ZONES_JSON이 비어 있어 위험구역 출입 감지가 비활성화되어 있습니다. "
                "카메라 화면 기준 폴리곤 좌표를 등록해야 동작합니다."
            )

    def _load_zones(self) -> list[dict]:
        zones = []
        for raw_zone in settings.DANGER_ZONES:
            name = raw_zone.get("name")
            polygon = raw_zone.get("polygon")
            if not name or not polygon or len(polygon) < 3:
                logger.warning("잘못된 DANGER_ZONES 항목을 건너뜁니다: %s", raw_zone)
                continue
            zones.append({"name": name, "polygon": np.array(polygon, dtype=np.float32)})
        return zones

    def evaluate(self, detections: list[dict]) -> dict:
        """
        detections: PPEDetector.detect()["detections"]를 그대로 받는다
        (Person을 포함한 전체 raw detection 목록).
        """
        intrusions: list[dict] = []

        for det in detections:
            if _normalize(det["class_name"]) not in self._person_names:
                continue
            point = _foot_point(det["bbox"])
            for zone in self._zones:
                if cv2.pointPolygonTest(zone["polygon"], point, False) >= 0:
                    intrusions.append(
                        {
                            "zone_name": zone["name"],
                            "confidence": det["confidence"],
                            "bbox": det["bbox"],
                        }
                    )

        violation = bool(intrusions)
        if violation:
            logger.info(
                "위험구역 출입 감지: %s", ", ".join(sorted({i["zone_name"] for i in intrusions}))
            )

        violation_types = sorted({f"{VIOLATION_ZONE_INTRUSION}:{i['zone_name']}" for i in intrusions})
        return {"violation": violation, "violation_types": violation_types, "intrusions": intrusions}
