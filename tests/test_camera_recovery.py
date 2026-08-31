"""
common/retry.py 단위 테스트 — "카메라 자동복구"에 대응하는 실제 지점.

이 시스템에는 Python 쪽에 카메라가 없다(카메라는 ESP32 펌웨어이고 자체 WiFi
재연결 로직을 갖고 있다 — esp32/src/main.cpp 참고, 이 저장소의 Python 서비스와는
무관). 24시간 운영 중 실제로 끊길 수 있는 지점은 receiver->inference,
inference->cloud/web 사이의 사내망 HTTP 호출이므로, 이 테스트는 스펙이 요구한
"첫 두 번은 실패, 세 번째는 성공" / "MAX_RETRY 초과 시 실패 유지" 시나리오를
그 실제 지점(request_with_retry)에 대해 검증한다.

pytest-asyncio 등 별도 플러그인 의존성을 추가하지 않기 위해, 각 테스트는 일반
(동기) 함수로 두고 내부에서 asyncio.run()으로 비동기 코드를 실행한다. asyncio.sleep은
monkeypatch로 무력화해서 테스트가 실제로 대기하지 않게 한다.
"""
import asyncio

import httpx
import pytest

from Quality.exception_handler import request_with_retry


class _ScriptedTransport(httpx.AsyncBaseTransport):
    """호출될 때마다 미리 정해둔 응답을 순서대로 돌려주는 fake transport."""

    def __init__(self, responses: list[int]):
        self._responses = list(responses)
        self.call_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.call_count += 1
        status = self._responses[min(self.call_count, len(self._responses)) - 1]
        return httpx.Response(status, json={"ok": status < 400}, request=request)


class _AlwaysConnectionError(httpx.AsyncBaseTransport):
    def __init__(self):
        self.call_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.call_count += 1
        raise httpx.ConnectError("connection refused", request=request)


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    """백오프 대기 없이 즉시 재시도하도록 asyncio.sleep을 무력화한다."""

    async def _fast_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)


def test_first_two_reads_fail_third_succeeds():
    """
    스펙의 Mock Camera 시나리오(read()=False, False, True)를 실제 취약 지점인
    HTTP 재시도에 대해 재현한다 — 첫 두 번은 5xx, 세 번째는 200.
    """

    async def _run():
        transport = _ScriptedTransport([503, 503, 200])
        async with httpx.AsyncClient(transport=transport, base_url="http://inference") as client:
            response = await request_with_retry(
                client, "POST", "/internal/infer", max_attempts=5, backoff_base_sec=0.01
            )
        return response, transport

    response, transport = asyncio.run(_run())
    assert response.status_code == 200
    assert transport.call_count == 3


def test_exceeding_max_retry_raises_last_error():
    """MAX_CAMERA_RETRY(여기서는 max_attempts)를 초과하는 연속 실패는 예외로 올라온다."""

    async def _run():
        transport = _AlwaysConnectionError()
        async with httpx.AsyncClient(transport=transport, base_url="http://inference") as client:
            with pytest.raises(httpx.ConnectError):
                await request_with_retry(
                    client, "POST", "/internal/infer", max_attempts=3, backoff_base_sec=0.01
                )
        return transport

    transport = asyncio.run(_run())
    assert transport.call_count == 3


@pytest.mark.parametrize(
    "responses, expected_calls, expect_success",
    [
        ([200], 1, True),
        ([503, 200], 2, True),
        ([503, 503, 503], 3, False),
        ([500, 500, 200], 3, True),
    ],
)
def test_retry_scenarios(responses, expected_calls, expect_success):
    async def _run():
        transport = _ScriptedTransport(responses)
        async with httpx.AsyncClient(transport=transport, base_url="http://cloud") as client:
            if expect_success:
                response = await request_with_retry(
                    client, "POST", "/internal/violations", max_attempts=3, backoff_base_sec=0.01
                )
                assert response.status_code == 200
            else:
                with pytest.raises(httpx.HTTPStatusError):
                    await request_with_retry(
                        client, "POST", "/internal/violations", max_attempts=3, backoff_base_sec=0.01
                    )
        return transport

    transport = asyncio.run(_run())
    assert transport.call_count == expected_calls


def test_client_error_is_not_retried():
    """4xx는 재시도해도 결과가 바뀌지 않으므로 즉시 예외를 올리고 재시도하지 않는다."""

    async def _run():
        transport = _ScriptedTransport([400, 200])
        async with httpx.AsyncClient(transport=transport, base_url="http://cloud") as client:
            with pytest.raises(httpx.HTTPStatusError):
                await request_with_retry(
                    client, "POST", "/internal/violations", max_attempts=5, backoff_base_sec=0.01
                )
        return transport

    transport = asyncio.run(_run())
    assert transport.call_count == 1
