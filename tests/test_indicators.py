import math
import pytest
from agent_trading_kit import indicators as ind

def test_sma_basic():
    assert ind.sma([1, 2, 3, 4, 5], 3) == [None, None, 2.0, 3.0, 4.0]

def test_sma_short_input():
    assert ind.sma([1, 2], 3) == [None, None]

def test_invalid_period():
    with pytest.raises(ValueError):
        ind.sma([1, 2], 0)
    with pytest.raises(ValueError):
        ind.ema([1, 2], -1)

def test_ema_seeded_with_sma_and_recursion():
    v = [1, 2, 3, 4, 5]
    e = ind.ema(v, 3)
    assert e[:2] == [None, None]
    assert e[2] == 2.0
    a = 0.5
    assert e[3] == pytest.approx(a * 4 + (1 - a) * 2.0)
    assert e[4] == pytest.approx(a * 5 + (1 - a) * e[3])

def test_rsi_all_gains_is_100():
    assert ind.rsi(list(range(1, 30)), 14)[-1] == 100.0

def test_rsi_all_losses_is_0():
    assert ind.rsi(list(range(30, 1, -1)), 14)[-1] == 0.0

def test_rsi_bounds_and_warmup():
    closes = [44, 44.3, 44.1, 43.6, 44.3, 44.8, 45.1, 45.4, 45.4, 45.8, 46, 45.6, 46.3, 46.2, 46.1, 46.4, 46.5]
    r = ind.rsi(closes, 14)
    assert all(x is None for x in r[:14])
    assert all(0 <= x <= 100 for x in r[14:])
    # Independent recomputation with Wilder smoothing
    gains = [max(closes[i] - closes[i - 1], 0) for i in range(1, 15)]
    losses = [max(closes[i - 1] - closes[i], 0) for i in range(1, 15)]
    ag, al = sum(gains) / 14, sum(losses) / 14
    assert r[14] == pytest.approx(100 - 100 / (1 + ag / al))
    ch = closes[15] - closes[14]
    ag, al = (ag * 13 + max(ch, 0)) / 14, (al * 13 + max(-ch, 0)) / 14
    assert r[15] == pytest.approx(100 - 100 / (1 + ag / al))

def test_true_range_and_atr():
    h = [10, 11, 12, 11]
    l = [9, 9.5, 10, 9]
    c = [9.5, 10.5, 11, 9.5]
    tr = ind.true_range(h, l, c)
    assert tr == [1, 1.5, 2, 2]
    a = ind.atr(h, l, c, 2)
    assert a[1] == pytest.approx(1.25)
    assert a[2] == pytest.approx((1.25 + 2) / 2)

def test_bollinger():
    c = [1, 2, 3, 4, 5]
    mid, up, lo = ind.bollinger_bands(c, 5, 2)
    sd = math.sqrt(2)
    assert mid[-1] == 3
    assert up[-1] == pytest.approx(3 + 2 * sd)
    assert lo[-1] == pytest.approx(3 - 2 * sd)

def test_vwap_cumulative_and_rolling():
    h = [10, 12]; l = [8, 10]; c = [9, 11]; v = [1, 3]
    cum = ind.vwap(h, l, c, v)
    assert cum[0] == pytest.approx(9)
    assert cum[1] == pytest.approx((9 * 1 + 11 * 3) / 4)
    roll = ind.vwap(h, l, c, v, period=1)
    assert roll == [pytest.approx(9), pytest.approx(11)]

def test_vwap_session_reset():
    h = [10, 12, 20]; l = [8, 10, 18]; c = [9, 11, 19]; v = [1, 1, 1]
    s = ind.vwap(h, l, c, v, session_ids=["a", "a", "b"])
    assert s[2] == pytest.approx(19)

def test_vwap_zero_volume_none():
    assert ind.vwap([1], [1], [1], [0]) == [None]

def test_noise_ratio():
    # full-body bar -> noise 0; doji -> noise 1
    assert ind.bar_noise(10, 12, 10, 12) == 0
    assert ind.bar_noise(10, 12, 8, 10) == 1
    assert ind.bar_noise(10, 10, 10, 10) == 1
    nr = ind.noise_ratio([10, 10], [12, 12], [10, 8], [12, 10], 2)
    assert nr == [None, 0.5]

def test_realized_volatility():
    rv = ind.realized_volatility([100, 101, 100, 102, 101], 3)
    assert rv[:3] == [None, None, None]
    assert rv[3] > 0
