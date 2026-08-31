"""Backend/tests 공용 fixture — server.py/detection.py/config.py를 flat 모듈로 로드한다."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _reset_backend_module_cache() -> None:
    for name in ("server", "detection", "config"):
        sys.modules.pop(name, None)


@pytest.fixture
def sample_jpeg_bytes() -> bytes:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return buf.tobytes()


@pytest.fixture
def load_server():
    """server.py를 매번 새로 import해서 반환하는 팩토리 (테스트간 전역 상태 격리)."""

    def _load():
        sys.path.insert(0, str(BACKEND_ROOT))
        _reset_backend_module_cache()
        import server

        return server

    return _load


@pytest.fixture
def load_detection():
    """detection.py를 매번 새로 import해서 반환하는 팩토리."""

    def _load():
        sys.path.insert(0, str(BACKEND_ROOT))
        _reset_backend_module_cache()
        import detection

        return detection

    return _load
