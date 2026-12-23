import pytest

from feeds.broker_bridge import KotakNeoV3Bridge as B


def _b():
    b = B.__new__(B)
    b.connected, b.live_orders_armed, b.last_error = True, True, ""
    return b


def test_read_retries_rate_limit_then_succeeds():
    calls = []

    def fn():
        calls.append(1)
        return {"stat": "Not_Ok", "errMsg": "429 Too Many Requests"} if len(calls) < 3 else {"data": [1]}

    assert _b()._read(fn, "positions", sleep=lambda s: None) == {"data": [1]} and len(calls) == 3


def test_read_gives_up_and_reports():
    b = _b()
    with pytest.raises(RuntimeError):
        b._read(lambda: "too many requests", "positions", attempts=2, sleep=lambda s: None)
    assert "gave up" in b.last_error and b.connected


def test_expired_session_disconnects_and_disarms():
    b = _b()
    with pytest.raises(RuntimeError, match="log in again"):
        b._read(lambda: {"stCode": "1037"}, "positions", sleep=lambda s: None)
    assert not b.connected and not b.live_orders_armed


def test_numbers_in_payload_are_not_mistaken_for_errors():
    payload = {"data": {"candles": [["2026-12-21T09:15:00", 401.0, 1037.5, 401, 1037, 429]]}}
    assert not B._session_dead(payload) and not B._rate_limited(payload)
    assert B._session_dead({"stCode": "1037"}) and B._rate_limited({"errMsg": "429 Too Many Requests"})
    assert not B._session_dead([{"price": 401}])
