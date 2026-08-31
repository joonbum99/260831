"""
웹 대시보드(web/server.js)로 실시간 이벤트를 push하는 클라이언트.

web은 Supabase를 직접 조회하지 않고, 아래 3개 엔드포인트로 들어오는 이벤트를
Socket.IO로 그대로 브라우저에 재전송(broadcast)하는 구조다. 따라서 이 push가
실패하면 화면에 아무것도 뜨지 않는다 — 하지만 PPE 판정/Supabase 저장 자체는
web push 성공 여부와 무관하게 진행돼야 하므로, 예외는 여기서 흡수하고 로그만 남긴다.
"""
import logging

import httpx

from .config import settings

logger = logging.getLogger("inference")


async def _post_to_web(path: str, payload: dict) -> None:
    url = f"{settings.WEB_BASE_URL}{path}"
    try:
        async with httpx.AsyncClient(timeout=settings.WEB_TIMEOUT_SEC) as client:
            response = await client.post(url, json=payload)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("웹 대시보드 알림 실패 (%s): %s", path, exc)


async def push_live_frame(payload: dict) -> None:
    """매 판별마다 호출 — violation 여부와 무관하게 라이브 화면을 갱신한다."""
    await _post_to_web("/api/events/live-frame", payload)


async def push_violation(payload: dict) -> None:
    """violation=true인 새 이벤트에 대해서만 호출 — 토스트 알림 + 이력에 추가된다."""
    await _post_to_web("/api/events/violation", payload)


async def push_cloud_status(payload: dict) -> None:
    """Supabase 업로드 완료/실패 시 호출 — 이력 항목의 저장 상태 뱃지를 갱신한다."""
    await _post_to_web("/api/events/cloud-status", payload)
