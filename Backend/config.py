"""
[설정] 모델/판정/외부연동 값을 환경변수에서 읽는다. 실제 값은 저장소 루트 .env 참고.
숫자/리스트는 Quality.exception_handler의 안전 파서를 써서, 잘못된 값이 들어와도
서비스 시작을 막지 않고 WARNING + 기본값으로 대체한다.
"""
import os

from Quality.exception_handler import env_float, env_int, env_list


class Settings:
    # --- 학습모델(YOLO) ---
    MODEL_PATH: str = os.getenv("MODEL_PATH", "/app/model/best.onnx")
    CONFIDENCE_THRESHOLD: float = env_float("CONFIDENCE_THRESHOLD", 0.40)
    IOU_THRESHOLD: float = env_float("IOU_THRESHOLD", 0.45)
    INPUT_SIZE: int = env_int("INPUT_SIZE", 640)  # export_onnx.py의 imgsz와 일치해야 함
    MODEL_NAME: str = os.getenv("MODEL_NAME", "PPE-YOLO")
    MODEL_VERSION: str = os.getenv("MODEL_VERSION", "1.0")

    # --- 검출조건: 공통(사람) ---
    PERSON_CLASSES: list[str] = env_list("PERSON_CLASSES", "Person,person")

    # --- 검출조건: 보호구 미착용 ---
    NO_HELMET_CLASSES: list[str] = env_list("NO_HELMET_CLASSES", "NO-Hardhat,no_helmet,without_helmet")
    NO_VEST_CLASSES: list[str] = env_list("NO_VEST_CLASSES", "NO-Safety Vest,no_vest,without_vest")

    # --- 검출조건: 가동설비 접근 ---
    MACHINERY_CLASSES: list[str] = env_list("MACHINERY_CLASSES", "machinery,vehicle")
    MACHINERY_PROXIMITY_MARGIN_PX: int = env_int("MACHINERY_PROXIMITY_MARGIN_PX", 60)

    # --- 검출조건: 쓰러짐 ---
    COLLAPSE_ASPECT_RATIO_THRESHOLD: float = env_float("COLLAPSE_ASPECT_RATIO_THRESHOLD", 1.4)
    COLLAPSE_CONFIRM_COUNT: int = env_int("COLLAPSE_CONFIRM_COUNT", 2)
    COLLAPSE_CONFIRM_WINDOW_SEC: float = env_float("COLLAPSE_CONFIRM_WINDOW_SEC", 30.0)
    COLLAPSE_MAX_TRACKED_DEVICES: int = env_int("COLLAPSE_MAX_TRACKED_DEVICES", 200)

    # --- 검출조건: 위험구역(보류, 기본 비활성) ---
    DANGER_PANEL_CLASSES: list[str] = env_list("DANGER_PANEL_CLASSES", "")
    DANGER_PANEL_PROXIMITY_MARGIN_PX: int = env_int("DANGER_PANEL_PROXIMITY_MARGIN_PX", 60)

    # --- 알람 중복 방지 ---
    EVENT_COOLDOWN_SEC: float = env_float("EVENT_COOLDOWN_SEC", 5.0)
    COOLDOWN_TRACKER_MAX_KEYS: int = env_int("COOLDOWN_TRACKER_MAX_KEYS", 1000)
    DEFAULT_DEVICE_ID: str = os.getenv("DEFAULT_DEVICE_ID", "unknown-device")

    # --- 외부연동: Database/cloud (violation일 때만 호출) ---
    CLOUD_URL: str = os.getenv("CLOUD_URL", "http://cloud:8002")
    CLOUD_TIMEOUT_SEC: float = env_float("CLOUD_TIMEOUT_SEC", 10.0)
    CLOUD_MAX_RETRIES: int = env_int("CLOUD_MAX_RETRIES", 3)
    CLOUD_RETRY_BACKOFF_BASE_SEC: float = env_float("CLOUD_RETRY_BACKOFF_BASE_SEC", 0.5)

    # --- 외부연동: web 대시보드 (판별마다 push, best-effort) ---
    WEB_BASE_URL: str = os.getenv("WEB_BASE_URL", "http://localhost:4000")
    WEB_TIMEOUT_SEC: float = env_float("WEB_TIMEOUT_SEC", 5.0)
    WEB_MAX_RETRIES: int = env_int("WEB_MAX_RETRIES", 2)

    # --- 안정성: 로깅/메모리 (Quality) ---
    MEMORY_WARNING_MB: float = env_float("MEMORY_WARNING_MB", 1024.0)
    MEMORY_CHECK_INTERVAL_SEC: float = env_float("MEMORY_CHECK_INTERVAL_SEC", 60.0)


settings = Settings()
