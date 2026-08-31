"""
inference 서비스 설정.

미착용 class 이름은 절대 코드에 하드코딩하지 않고 환경변수로 주입받는다.
실제 모델의 class 이름은 tools/inspect_model.py 로 먼저 확인해야 한다.
"""
import os


def _split_env_list(raw: str) -> list[str]:
    """쉼표로 구분된 환경변수 값을 리스트로 변환한다. 앞뒤 공백은 제거한다."""
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings:
    MODEL_PATH: str = os.getenv("MODEL_PATH", "/app/model/best.onnx")

    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.40"))
    IOU_THRESHOLD: float = float(os.getenv("IOU_THRESHOLD", "0.45"))

    # YOLO 입력 이미지 크기 (export_onnx.py의 imgsz와 반드시 일치해야 함)
    INPUT_SIZE: int = int(os.getenv("INPUT_SIZE", "640"))

    # 미착용으로 판정할 class 이름 후보 목록 (모델마다 이름이 다를 수 있어 여러 개 등록 가능)
    NO_HELMET_CLASSES: list[str] = _split_env_list(
        os.getenv("NO_HELMET_CLASSES", "NO-Hardhat,no_helmet,without_helmet")
    )
    NO_VEST_CLASSES: list[str] = _split_env_list(
        os.getenv("NO_VEST_CLASSES", "NO-Safety Vest,no_vest,without_vest")
    )

    # 사람으로 인식할 class 이름 후보. violation은 사람이 감지된 경우에만 판정한다
    # (사람 없이 방치된 안전모/조끼 물체만으로는 미착용 판정을 하지 않기 위함).
    PERSON_CLASSES: list[str] = _split_env_list(os.getenv("PERSON_CLASSES", "Person,person"))

    # violation 발생 시에만 호출되는 cloud 서비스 내부 주소
    CLOUD_URL: str = os.getenv("CLOUD_URL", "http://cloud:8002")
    CLOUD_TIMEOUT_SEC: float = float(os.getenv("CLOUD_TIMEOUT_SEC", "10"))

    # 웹 대시보드(web/server.js) 주소. web은 Supabase를 직접 조회하지 않고
    # /api/events/{live-frame,violation,cloud-status}로 push되는 이벤트만 화면에 표시하므로
    # 반드시 웹이 실제로 떠 있는 호스트를 가리켜야 한다 (RPi5와 웹이 다른 PC면 localhost 불가).
    WEB_BASE_URL: str = os.getenv("WEB_BASE_URL", "http://localhost:4000")
    WEB_TIMEOUT_SEC: float = float(os.getenv("WEB_TIMEOUT_SEC", "5"))

    # 같은 device_id + violation_types 조합의 재업로드를 막는 cooldown (초)
    EVENT_COOLDOWN_SEC: float = float(os.getenv("EVENT_COOLDOWN_SEC", "5"))

    MODEL_NAME: str = os.getenv("MODEL_NAME", "PPE-YOLO")
    MODEL_VERSION: str = os.getenv("MODEL_VERSION", "1.0")

    # --- Safety-Feature/Danger_zone.py: 위험구역 출입 감지 ---
    # 카메라 각도가 고정되지 않으므로(화면 좌표 캘리브레이션 불가), 위험구역 팻말/표지판
    # 자체를 모델이 학습한 별도 class로 매 프레임 인식하고, 그 팻말 bbox 주변에 사람이
    # 접근하면 출입으로 판정한다 (아래 Operation.py의 가동설비 접근 판정과 동일한 방식).
    # 팻말 class를 학습하지 않았다면 비워두면 된다(비활성화) — Backend/README.md 참고.
    DANGER_PANEL_CLASSES: list[str] = _split_env_list(os.getenv("DANGER_PANEL_CLASSES", ""))
    DANGER_PANEL_PROXIMITY_MARGIN_PX: int = int(os.getenv("DANGER_PANEL_PROXIMITY_MARGIN_PX", "60"))

    # --- Safety-Feature/Operation.py: 가동설비 접근 감지 ---
    MACHINERY_CLASSES: list[str] = _split_env_list(os.getenv("MACHINERY_CLASSES", "machinery,vehicle"))
    MACHINERY_PROXIMITY_MARGIN_PX: int = int(os.getenv("MACHINERY_PROXIMITY_MARGIN_PX", "60"))

    # --- Safety-Feature/Collapse.py: 쓰러짐 감지 ---
    # bbox 가로/세로 비율이 이 값 이상이면 쓰러짐 후보로 본다 (서 있으면 세로로 긴 bbox가 나옴).
    COLLAPSE_ASPECT_RATIO_THRESHOLD: float = float(os.getenv("COLLAPSE_ASPECT_RATIO_THRESHOLD", "1.4"))
    # 같은 device에서 이 횟수만큼 연속으로 쓰러짐 후보가 감지돼야 확정 알람을 올린다 (오탐 방지).
    COLLAPSE_CONFIRM_COUNT: int = int(os.getenv("COLLAPSE_CONFIRM_COUNT", "2"))
    # 이 시간(초) 안에 연속으로 감지되지 않으면 카운트를 리셋한다.
    COLLAPSE_CONFIRM_WINDOW_SEC: float = float(os.getenv("COLLAPSE_CONFIRM_WINDOW_SEC", "30"))


settings = Settings()
