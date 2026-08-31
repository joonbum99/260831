"""
[로깅] receiver+inference+cloud 3개 서비스가 공유하는 로그 설정.
콘솔 + 일 단위 로테이션 파일(7일 보관, UTF-8) 한 곳에서만 구성한다.
"""
import logging
import logging.handlers
import logging.config
import os
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-8s %(name)s %(filename)s:%(lineno)d %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_configured: set[str] = set()  # setup_logging() 중복 호출 방지 가드


def setup_logging(service_name: str, log_dir: str | None = None, level: str | None = None) -> None:
    """서비스 시작 시 1회 호출. 같은 이름으로 재호출되면 아무 것도 하지 않는다."""
    if service_name in _configured:
        return
    _configured.add(service_name)

    lvl = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_dir_path = Path(log_dir or os.getenv("LOG_DIR", "logs"))
    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = log_dir_path / f"{service_name}.log"

    # uvicorn 자체 로거를 우리 핸들러로 재배선 + propagate=False -> 로그 중복 출력 방지.
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"standard": {"format": _FORMAT, "datefmt": _DATEFMT}},
        "handlers": {
            "console": {"class": "logging.StreamHandler", "formatter": "standard", "level": lvl},
            "file": {
                "class": "logging.handlers.TimedRotatingFileHandler", "formatter": "standard", "level": lvl,
                "filename": str(log_file), "when": "midnight", "backupCount": 7, "encoding": "utf-8",
            },
        },
        "root": {"level": lvl, "handlers": ["console", "file"]},
        "loggers": {
            name: {"handlers": ["console", "file"], "level": lvl, "propagate": False}
            for name in ("uvicorn", "uvicorn.error", "uvicorn.access")
        },
    })


def _reset_for_testing() -> None:
    """테스트 전용: setup_logging() 1회-호출 가드를 초기화한다."""
    _configured.clear()
