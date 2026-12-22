"""Technical indicators - pure Python 3 standard library only.

All functions return lists aligned to the input length. Positions where the
indicator is not yet defined (warm-up) contain ``None``.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

OptList = List[Optional[float]]


def _check_period(period: int) -> None:
    if not isinstance(period, int) or isinstance(period, bool) or period <= 0:
        raise ValueError("period must be a positive integer")


def sma(values: Sequence[float], period: int) -> OptList:
    """Simple moving average."""
    _check_period(period)
    out: OptList = [None] * len(values)
    if len(values) < period:
        return out
    window_sum = float(sum(values[:period]))
    out[period - 1] = window_sum / period
    for i in range(period, len(values)):
        window_sum += values[i] - values[i - period]
        out[i] = window_sum / period
    return out


def ema(values: Sequence[float], period: int) -> OptList:
    """Exponential moving average, seeded with the SMA of the first ``period`` values."""
    _check_period(period)
    out: OptList = [None] * len(values)
    if len(values) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    prev = float(sum(values[:period])) / period
    out[period - 1] = prev
    for i in range(period, len(values)):
        prev = alpha * values[i] + (1.0 - alpha) * prev
        out[i] = prev
    return out


def rsi(closes: Sequence[float], period: int = 14) -> OptList:
    """Wilder's RSI (0..100). Returns 100 if there are no losses, 50 if flat."""
    _check_period(period)
    n = len(closes)
    out: OptList = [None] * n
    if n <= period:
        return out
    gains = losses = 0.0
    for i in range(1, period + 1):
        ch = closes[i] - closes[i - 1]
        if ch >= 0:
            gains += ch
        else:
            losses -= ch
    avg_gain = gains / period
    avg_loss = losses / period

    def _rsi(g: float, l: float) -> float:
        if l == 0:
            return 100.0 if g > 0 else 50.0
        return 100.0 - 100.0 / (1.0 + g / l)

    out[period] = _rsi(avg_gain, avg_loss)
    for i in range(period + 1, n):
        ch = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(ch, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-ch, 0.0)) / period
        out[i] = _rsi(avg_gain, avg_loss)
    return out


def true_range(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float]) -> List[float]:
    """True range series. TR[0] = high[0] - low[0]."""
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs, lows, closes must have equal length")
    out: List[float] = []
    for i in range(len(highs)):
        if i == 0:
            out.append(highs[0] - lows[0])
        else:
            pc = closes[i - 1]
            out.append(max(highs[i] - lows[i], abs(highs[i] - pc), abs(lows[i] - pc)))
    return out


def atr(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], period: int = 14) -> OptList:
    """Wilder-smoothed Average True Range."""
    _check_period(period)
    tr = true_range(highs, lows, closes)
    n = len(tr)
    out: OptList = [None] * n
    if n < period:
        return out
    prev = sum(tr[:period]) / period
    out[period - 1] = prev
    for i in range(period, n):
        prev = (prev * (period - 1) + tr[i]) / period
        out[i] = prev
    return out


def stdev(values: Sequence[float], period: int) -> OptList:
    """Rolling population standard deviation (classic Bollinger Bands convention)."""
    _check_period(period)
    out: OptList = [None] * len(values)
    for i in range(period - 1, len(values)):
        w = values[i - period + 1 : i + 1]
        m = sum(w) / period
        out[i] = math.sqrt(sum((x - m) ** 2 for x in w) / period)
    return out


def bollinger_bands(
    closes: Sequence[float], period: int = 20, num_std: float = 2.0
) -> Tuple[OptList, OptList, OptList]:
    """Return (middle, upper, lower)."""
    mid = sma(closes, period)
    sd = stdev(closes, period)
    upper: OptList = [None] * len(closes)
    lower: OptList = [None] * len(closes)
    for i in range(len(closes)):
        if mid[i] is not None and sd[i] is not None:
            upper[i] = mid[i] + num_std * sd[i]
            lower[i] = mid[i] - num_std * sd[i]
    return mid, upper, lower


def vwap(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    period: Optional[int] = None,
    session_ids: Optional[Sequence] = None,
) -> OptList:
    """VWAP of typical price (H+L+C)/3.

    * ``period`` given: rolling VWAP over the last ``period`` bars.
    * ``session_ids`` given: anchored VWAP reset whenever the session id changes.
    * otherwise: cumulative VWAP from the first bar.
    Windows with zero volume yield ``None``.
    """
    n = len(closes)
    if not (len(highs) == len(lows) == n == len(volumes)):
        raise ValueError("inputs must have equal length")
    tp = [(highs[i] + lows[i] + closes[i]) / 3.0 for i in range(n)]
    out: OptList = [None] * n
    if period is not None:
        _check_period(period)
        for i in range(period - 1, n):
            pv = sum(tp[j] * volumes[j] for j in range(i - period + 1, i + 1))
            vv = sum(volumes[j] for j in range(i - period + 1, i + 1))
            out[i] = pv / vv if vv > 0 else None
        return out
    pv = vv = 0.0
    for i in range(n):
        if session_ids is not None and i > 0 and session_ids[i] != session_ids[i - 1]:
            pv = vv = 0.0
        pv += tp[i] * volumes[i]
        vv += volumes[i]
        out[i] = pv / vv if vv > 0 else None
    return out


def bar_noise(open_: float, high: float, low: float, close: float) -> float:
    """Noise of one bar: 1 - |close - open| / (high - low); 1.0 if high == low."""
    rng = high - low
    if rng <= 0:
        return 1.0
    return 1.0 - abs(close - open_) / rng


def noise_ratio(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    period: int = 20,
) -> OptList:
    """Rolling mean single-bar noise over ``period`` bars (noise ratio)."""
    _check_period(period)
    noises = [bar_noise(opens[i], highs[i], lows[i], closes[i]) for i in range(len(closes))]
    return sma(noises, period)


def realized_volatility(
    closes: Sequence[float], period: int = 20, annualize: Optional[float] = None
) -> OptList:
    """Rolling sample stdev of simple returns; optionally multiplied by sqrt(annualize)."""
    _check_period(period)
    n = len(closes)
    rets: List[Optional[float]] = [None] + [
        (closes[i] / closes[i - 1] - 1.0) if closes[i - 1] else 0.0 for i in range(1, n)
    ]
    out: OptList = [None] * n
    for i in range(period, n):
        w = [r for r in rets[i - period + 1 : i + 1] if r is not None]
        if len(w) < 2:
            continue
        m = sum(w) / len(w)
        sd = math.sqrt(sum((x - m) ** 2 for x in w) / (len(w) - 1))
        out[i] = sd * math.sqrt(annualize) if annualize else sd
    return out
