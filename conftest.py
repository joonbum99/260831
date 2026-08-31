"""
Root conftest — repo root를 sys.path에 올려 테스트에서 `import Quality.x`가 되게 한다.

Database/cloud는 `app`이라는 패키지명을 쓰므로 기존 방식대로 그 테스트 파일이
직접 sys.path.insert + sys.modules 캐시 초기화를 한다(안 건드림). Backend는 이제
`config`/`detection`/`server` flat 모듈이라 이름 충돌이 없다.
"""
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from Quality.logger import setup_logging  # noqa: E402 (경로 등록 후에 import)


def pytest_configure(config):
    """
    backend/cloud의 진입 모듈은 import되는 순간 setup_logging()을 호출한다. 이게 어느
    테스트의 "call" phase 도중(즉 pytest caplog가 root logger에 자기 핸들러를 붙여놓은
    뒤) 처음 실행되면, dictConfig가 root의 핸들러 목록을 통째로 교체하면서 caplog
    핸들러까지 날아가 그 뒤로는 로그가 캡처되지 않는다.

    세션 시작 시점(어떤 테스트의 setup/call phase보다도 먼저)에 두 서비스 이름으로
    미리 한 번 구성해두면, 이후 실제 import 시점에는 setup_logging()의 1회 호출
    가드에 걸려 아무 것도 하지 않으므로 caplog와 항상 안전하게 공존한다.
    """
    for service_name in ("backend", "cloud"):
        setup_logging(service_name)
