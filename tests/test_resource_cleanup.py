"""
Quality/performance.py의 MemoryMonitor 시작/종료 생명주기 테스트.

MemoryMonitor는 각 서비스의 FastAPI lifespan에서 start()/stop()으로 관리된다
(Backend/server.py, Database/cloud/app/main.py). 여기서는 실제 uvicorn/psutil
프로세스 전체를 띄우지 않고 MemoryMonitor 자체의 백그라운드 태스크가 정상적으로
시작/취소되는지, 예외 발생 시에도 자원이 새지 않는지를 검증한다.
"""
import asyncio

import pytest

from Quality.performance import MemoryMonitor


def test_start_then_stop_cancels_background_task_cleanly():
    async def _run():
        monitor = MemoryMonitor("test-service", interval_sec=0.02, warning_threshold_mb=999_999)
        monitor.start()
        await asyncio.sleep(0.05)
        assert monitor.last_rss_mb is not None

        await monitor.stop()
        assert monitor._task is None

    asyncio.run(_run())


def test_stop_is_safe_when_never_started():
    """start()를 호출하지 않은 상태에서 stop()을 불러도 예외 없이 끝나야 한다."""

    async def _run():
        monitor = MemoryMonitor("test-service", interval_sec=1.0)
        await monitor.stop()  # no-op, 예외 없어야 함

    asyncio.run(_run())


def test_start_is_idempotent():
    """start()를 두 번 불러도 백그라운드 태스크가 중복 생성되지 않는다."""

    async def _run():
        monitor = MemoryMonitor("test-service", interval_sec=0.02)
        monitor.start()
        first_task = monitor._task
        monitor.start()
        second_task = monitor._task
        await monitor.stop()
        return first_task, second_task

    first_task, second_task = asyncio.run(_run())
    assert first_task is second_task


def test_high_memory_usage_logs_warning(caplog):
    """임계치를 아주 낮게 잡으면(0MB) 다음 샘플링에서 WARNING이 남아야 한다."""

    async def _run():
        monitor = MemoryMonitor("test-service", interval_sec=0.02, warning_threshold_mb=0)
        caplog.set_level("WARNING", logger="Quality.performance")
        monitor.start()
        await asyncio.sleep(0.05)
        await monitor.stop()

    asyncio.run(_run())
    assert any("High memory usage detected" in r.getMessage() for r in caplog.records)


def test_sampling_exception_does_not_crash_background_task(monkeypatch, caplog):
    """
    _sample_once()이 예외를 던져도(예: psutil이 순간적으로 실패) 백그라운드 루프
    자체는 죽지 않고 다음 주기에 계속 시도해야 한다 (except: pass가 아니라
    logger.exception으로 남기고 계속 도는 구조인지 확인).
    """

    async def _run():
        monitor = MemoryMonitor("test-service", interval_sec=0.02)
        call_count = {"n": 0}

        def _flaky_sample():
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("psutil 순간 오류")

        monkeypatch.setattr(monitor, "_sample_once", _flaky_sample)
        caplog.set_level("ERROR", logger="Quality.performance")

        monitor.start()
        await asyncio.sleep(0.1)
        await monitor.stop()
        return call_count["n"]

    call_count = asyncio.run(_run())
    assert call_count >= 2  # 첫 실패 이후에도 루프가 계속 돌았다.
    assert any("메모리 사용량 측정 실패" in r.getMessage() for r in caplog.records)
    assert any(r.exc_info is not None for r in caplog.records)


def test_release_resources_on_multiple_monitors_independently():
    """서로 다른 서비스의 MemoryMonitor가 독립적으로 시작/정지되는지 확인한다."""

    async def _run():
        backend_monitor = MemoryMonitor("backend", interval_sec=0.02)
        cloud_monitor = MemoryMonitor("cloud", interval_sec=0.02)

        backend_monitor.start()
        cloud_monitor.start()
        await asyncio.sleep(0.05)

        await backend_monitor.stop()
        assert backend_monitor._task is None
        assert cloud_monitor._task is not None  # 아직 살아있어야 함

        await cloud_monitor.stop()
        assert cloud_monitor._task is None

    asyncio.run(_run())
