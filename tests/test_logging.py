"""
common/logging_config.py 단위 테스트.

실제 서비스(uvicorn)를 띄우지 않고, dictConfig가 만드는 로그 파일/포맷/레벨과
중복 핸들러 방지 동작만 검증한다.
"""
import logging

import pytest

from Quality.logger import setup_logging

# 이 파일의 테스트들은 매번 새로운 고유 service_name을 쓰므로(다른 테스트와 겹치지
# 않음) common.logging_config._reset_for_testing()으로 가드를 초기화할 필요가 없다 —
# 오히려 초기화하면 root conftest.py의 pytest_configure가 미리 구성해둔
# backend/cloud 가드까지 같이 지워져서, 이후 그 서비스 모듈을 import하는
# 다른 테스트에서 caplog가 깨지는 문제가 생긴다.


@pytest.fixture(autouse=True)
def _close_log_handlers_after_test():
    """
    테스트가 끝나면 root logger에 붙은 파일 핸들러를 명시적으로 close()한다.
    안 하면(특히 Windows에서) TimedRotatingFileHandler가 로그 파일을 계속 열고
    있어 tmp_path 정리 시 파일 잠금 문제가 생길 수 있다 — 자원 정리 요구사항의 실례다.
    """
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.close()
            root.removeHandler(handler)


def test_setup_logging_creates_rotating_file_with_expected_format(tmp_path, caplog):
    setup_logging("test-service", log_dir=str(tmp_path), level="INFO")

    logger = logging.getLogger("test-service")
    caplog.set_level(logging.INFO)
    logger.info("hello world")

    log_file = tmp_path / "test-service.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "hello world" in content
    assert "INFO" in content
    # format에 filename:lineno가 포함되는지 (스펙 요구사항: "어느 파일, 어느 라인" 추적)
    assert "test_logging.py" in content


def test_setup_logging_is_idempotent_per_service(tmp_path):
    """같은 service_name으로 두 번 호출해도 root logger의 핸들러가 늘어나지 않는다."""
    setup_logging("dup-service", log_dir=str(tmp_path))
    handler_count_after_first = len(logging.getLogger().handlers)

    setup_logging("dup-service", log_dir=str(tmp_path))
    handler_count_after_second = len(logging.getLogger().handlers)

    assert handler_count_after_first == handler_count_after_second


def test_logger_exception_preserves_traceback(tmp_path):
    """
    logger.exception()이 실제로 traceback 정보를 남기는지 확인한다.

    (caplog가 아니라 로그 파일 내용을 직접 검사한다: setup_logging()은 root logger의
    핸들러를 dictConfig로 통째로 재구성하는데, 이걸 테스트 "call" phase 도중 새 이름으로
    호출하면 pytest가 그 phase에 붙여둔 caplog 핸들러까지 같이 날아가서 캡처가 안 된다 —
    이미 구성된 서비스 로거를 caplog로 검사하는 방법은 아래
    test_caplog_captures_records_on_preconfigured_logger를 참고.)
    """
    setup_logging("exc-service", log_dir=str(tmp_path), level="DEBUG")
    logger = logging.getLogger("exc-service")

    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("something failed")

    log_file = tmp_path / "exc-service.log"
    file_content = log_file.read_text(encoding="utf-8")
    assert "something failed" in file_content
    assert "ERROR" in file_content
    assert "Traceback (most recent call last)" in file_content
    assert "ValueError: boom" in file_content


def test_caplog_captures_records_on_preconfigured_logger(caplog):
    """
    이미 setup_logging()이 구성해둔(root conftest.py의 pytest_configure에서 서비스별로
    미리 1회 호출됨) "backend" 로거를 대상으로, caplog가 실제 log message와 level을
    정확히 캡처하는지 확인한다 — 단순히 logger 함수 호출 여부만 보지 않는다.
    """
    logger = logging.getLogger("backend")
    caplog.set_level(logging.WARNING, logger="backend")

    logger.warning("Frame 일시 수신 실패")
    logger.info("이 메시지는 WARNING 미만이라 캡처되지 않아야 한다")

    messages = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "backend"]
    assert ("WARNING", "Frame 일시 수신 실패") in messages
    assert not any(msg == "이 메시지는 WARNING 미만이라 캡처되지 않아야 한다" for _, msg in messages)


@pytest.mark.parametrize("level", ["DEBUG", "WARNING", "ERROR"])
def test_setup_logging_respects_configured_level(tmp_path, level):
    setup_logging(f"level-service-{level}", log_dir=str(tmp_path), level=level)
    logger = logging.getLogger(f"level-service-{level}")
    assert logger.getEffectiveLevel() == getattr(logging, level)
