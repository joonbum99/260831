"""
[예외처리 및 안정성]
1. 환경변수 안전 파싱 — 잘못된 .env 값이 서비스 시작 자체를 막지 않도록 WARNING+기본값 처리.
2. 서비스간 HTTP 재시도 — 카메라가 없는 구조라, 실제로 끊길 수 있는 지점(내부 HTTP 호출)에
   지수 백오프 재시도를 적용한다. 4xx는 재시도해도 결과가 같으므로 즉시 예외를 올린다.
"""
import asyncio
import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger("Quality.exception_handler")


# ===== 1. 환경변수 검증 (Config 오류 처리) =====
def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("환경변수 %s=%r 가 잘못돼 기본값 %s를 사용합니다.", name, raw, default)
        return default


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("환경변수 %s=%r 가 잘못돼 기본값 %s를 사용합니다.", name, raw, default)
        return default


def env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()] if raw else []


# ===== 2. HTTP 재시도 (네트워크 자동복구) =====
async def request_with_retry(
    client: httpx.AsyncClient, method: str, url: str, *,
    max_attempts: int = 3, backoff_base_sec: float = 0.5,
    logger: Optional[logging.Logger] = None, **kwargs,
) -> httpx.Response:
    log = logger or globals()["logger"]
    wait = backoff_base_sec

    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.request(method, url, **kwargs)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code < 500 or attempt >= max_attempts:
                raise
            log.warning("%s %s -> HTTP %d (시도 %d/%d)", method, url, exc.response.status_code, attempt, max_attempts)
        except httpx.RequestError as exc:
            if attempt >= max_attempts:
                raise
            log.warning("%s %s 연결 실패 (시도 %d/%d): %s", method, url, attempt, max_attempts, exc)
        await asyncio.sleep(wait)
        wait *= 2

    raise RuntimeError(f"request_with_retry misconfigured: max_attempts={max_attempts}")
