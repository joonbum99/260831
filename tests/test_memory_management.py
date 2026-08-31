"""
Quality/performance.py의 TTLBoundedDict, RollingLatencyWindow 메모리 관리 단위 테스트.

CooldownTracker/CollapseDetector(둘 다 Backend/detection.py)가 실전에서 무제한 dict
대신 이 구조를 쓴다. 여기서는 그 하부 자료구조 자체가 "200개를 넣어도 최대 개수
이상 쌓이지 않는지"를 검증한다.
"""
import time

import pytest

from Quality.performance import RollingLatencyWindow, TTLBoundedDict


def test_bounded_dict_evicts_oldest_when_over_capacity():
    cache = TTLBoundedDict(max_size=100)

    for i in range(200):
        cache.set(f"device-{i}", i)

    assert len(cache) == 100
    # 나중에 넣은 100개만 남아야 한다 (LRU: 가장 오래 전에 쓰인 항목부터 제거).
    assert cache.get("device-199") == 199
    assert cache.get("device-0") is None


def test_bounded_dict_get_touches_lru_order():
    cache = TTLBoundedDict(max_size=2)
    cache.set("a", 1)
    cache.set("b", 2)

    cache.get("a")  # a를 최근 사용으로 갱신
    cache.set("c", 3)  # 용량 초과 -> 가장 오래된 "b"가 제거되어야 함

    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_bounded_dict_ttl_expiry(monkeypatch):
    cache = TTLBoundedDict(max_size=10, ttl_sec=5)

    fake_now = [1000.0]
    monkeypatch.setattr(time, "time", lambda: fake_now[0])

    cache.set("device-1", "state")
    assert cache.get("device-1") == "state"

    fake_now[0] += 10  # TTL(5초) 초과
    assert cache.get("device-1") is None


def test_bounded_dict_pop_removes_entry():
    cache = TTLBoundedDict(max_size=10)
    cache.set("device-1", {"count": 1})

    popped = cache.pop("device-1")
    assert popped == {"count": 1}
    assert cache.get("device-1") is None
    # 존재하지 않는 key를 pop해도 기본값을 반환할 뿐 예외를 던지지 않는다.
    assert cache.pop("device-1", "default") == "default"


@pytest.mark.parametrize("max_size", [0, -1])
def test_bounded_dict_rejects_invalid_max_size(max_size):
    with pytest.raises(ValueError):
        TTLBoundedDict(max_size=max_size)


def test_rolling_latency_window_bounded_and_averages_recent_samples():
    window = RollingLatencyWindow(maxlen=3)
    for value in [10, 20, 30, 40, 50]:
        window.record(value)

    # maxlen=3이므로 최근 3개(30,40,50)만 남는다.
    assert window.sample_count == 3
    assert window.avg_ms == pytest.approx(40.0)


def test_rolling_latency_window_empty_avg_is_none():
    window = RollingLatencyWindow(maxlen=5)
    assert window.avg_ms is None
    assert window.sample_count == 0
