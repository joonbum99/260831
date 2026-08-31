"""
[성능 및 메모리관리]
1. TTLBoundedDict — 24시간 가동 중 device_id별로 무한히 쌓일 수 있는 상태(쿨다운/
   쓰러짐-연속횟수 추적)를 LRU+TTL로 크기 제한한다.
2. RollingLatencyWindow — 최근 추론 처리시간(ms) 이력 (여기서만 deque(maxlen=N) 사용).
3. MemoryMonitor — 프로세스 RSS/CPU를 주기적으로(요청마다 X) 로깅, 임계치 초과 시 WARNING.
4. build_health_response — HEALTHY/DEGRADED/ERROR 3단계 상태 판정.
"""
import asyncio
import logging
import os
import time
from collections import OrderedDict, deque
from typing import Any, Optional

try:
    import psutil
except ImportError:  # pragma: no cover - 각 서비스 requirements.txt의 런타임 의존성
    psutil = None

logger = logging.getLogger("Quality.performance")

HEALTHY, DEGRADED, ERROR = "HEALTHY", "DEGRADED", "ERROR"


# ===== 1. 크기 제한 캐시 (메모리 누수 방지) =====
class TTLBoundedDict:
    def __init__(self, max_size: int, ttl_sec: Optional[float] = None):
        if max_size <= 0:
            raise ValueError("max_size는 1 이상이어야 합니다.")
        self._max_size, self._ttl_sec = max_size, ttl_sec
        self._data: "OrderedDict[Any, tuple[float, Any]]" = OrderedDict()

    def _purge_expired(self) -> None:
        if self._ttl_sec is None:
            return
        now = time.time()
        for key in [k for k, (ts, _) in self._data.items() if (now - ts) > self._ttl_sec]:
            del self._data[key]

    def get(self, key: Any, default: Any = None) -> Any:
        self._purge_expired()
        entry = self._data.get(key)
        if entry is None:
            return default
        self._data.move_to_end(key)
        return entry[1]

    def set(self, key: Any, value: Any) -> None:
        self._purge_expired()
        self._data[key] = (time.time(), value)
        self._data.move_to_end(key)
        while len(self._data) > self._max_size:
            self._data.popitem(last=False)

    def pop(self, key: Any, default: Any = None) -> Any:
        entry = self._data.pop(key, None)
        return entry[1] if entry is not None else default

    def __len__(self) -> int:
        return len(self._data)


# ===== 2. 처리시간 이력 (헬스체크용) =====
class RollingLatencyWindow:
    def __init__(self, maxlen: int = 50):
        self._samples: "deque[float]" = deque(maxlen=maxlen)

    def record(self, elapsed_ms: float) -> None:
        self._samples.append(elapsed_ms)

    @property
    def avg_ms(self) -> Optional[float]:
        return sum(self._samples) / len(self._samples) if self._samples else None

    @property
    def sample_count(self) -> int:
        return len(self._samples)


# ===== 3. 메모리/CPU 모니터 (백그라운드 주기 측정) =====
class MemoryMonitor:
    def __init__(self, service_name: str, interval_sec: float = 60.0, warning_threshold_mb: float = 1024.0):
        self._service_name, self._interval_sec, self._warning_mb = service_name, interval_sec, warning_threshold_mb
        self._process = psutil.Process(os.getpid()) if psutil is not None else None
        self._task: Optional[asyncio.Task] = None
        self._last_rss_mb: Optional[float] = None

    @property
    def last_rss_mb(self) -> Optional[float]:
        return self._last_rss_mb

    def _sample_once(self) -> None:
        if self._process is None:
            return
        rss_mb = self._process.memory_info().rss / (1024 * 1024)
        cpu = self._process.cpu_percent(interval=None)
        self._last_rss_mb = rss_mb
        if rss_mb >= self._warning_mb:
            logger.warning("High memory usage detected: %.0f MB (threshold %.0f MB, service=%s)", rss_mb, self._warning_mb, self._service_name)
        else:
            logger.info("Memory usage: %.0f MB, CPU %.1f%% (service=%s)", rss_mb, cpu, self._service_name)

    async def _run(self) -> None:
        while True:
            try:
                self._sample_once()
            except Exception:  # noqa: BLE001
                logger.exception("메모리 사용량 측정 실패")
            await asyncio.sleep(self._interval_sec)

    def start(self) -> None:
        if psutil is None:
            logger.warning("psutil이 없어 메모리 모니터링을 건너뜁니다.")
            return
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None


# ===== 4. 헬스체크 상태 판정 =====
def build_health_response(
    *, dependency_ok: bool, dependency_message: str = "",
    memory_mb: Optional[float] = None, memory_warning_mb: Optional[float] = None,
    latency_window: Optional[RollingLatencyWindow] = None, last_activity_at: Optional[float] = None,
) -> dict:
    if not dependency_ok:
        status = ERROR
    elif memory_mb is not None and memory_warning_mb is not None and memory_mb >= memory_warning_mb:
        status = DEGRADED
    else:
        status = HEALTHY

    result: dict = {"health_status": status}
    if dependency_message:
        result["dependency_message"] = dependency_message
    if memory_mb is not None:
        result["memory_mb"] = round(memory_mb, 1)
    if latency_window is not None and latency_window.sample_count > 0:
        result["avg_latency_ms"] = round(latency_window.avg_ms, 1)
        result["sample_count"] = latency_window.sample_count
    if last_activity_at is not None:
        result["last_activity_seconds_ago"] = round(time.time() - last_activity_at, 1)
    return result
