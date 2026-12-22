"""Deterministic strategy signal generators (long-only, spot).

Every function takes a list of :class:`~agent_trading_kit.data.Bar` and returns a
list of :class:`Signal`, one per bar, aligned to the input. Signals at bar ``i``
use only information available at the close of bar ``i`` unless documented
otherwise (the volatility-breakout entry is an intrabar stop-buy that uses the
bar's high, which is the standard daily-bar simulation convention).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

from .data import Bar
from .indicators import atr, ema, noise_ratio, realized_volatility, rsi, sma, vwap

BUY, SELL, EXIT, HOLD = "BUY", "SELL", "EXIT", "HOLD"


@dataclass
class Signal:
    index: int
    timestamp: str
    strategy: str
    action: str
    price: Optional[float] = None
    stop: Optional[float] = None
    regime: Optional[str] = None
    reason_codes: List[str] = field(default_factory=list)
    meta: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


def _cols(bars: Sequence[Bar]):
    return (
        [b.open for b in bars],
        [b.high for b in bars],
        [b.low for b in bars],
        [b.close for b in bars],
        [b.volume for b in bars],
    )


# ---------------------------------------------------------------------------
# 1. Volatility Breakout (Larry Williams K) + Noise Ratio filter
# ---------------------------------------------------------------------------
def volatility_breakout(
    bars: Sequence[Bar],
    k: Optional[float] = None,
    noise_period: int = 20,
    max_noise: float = 0.6,
    exit_mode: str = "next_open",
) -> List[Signal]:
    """Buy when high[t] >= open[t] + K * (high[t-1] - low[t-1]).

    K defaults to the noise ratio of the previous ``noise_period`` bars (adaptive K).
    If that previous noise ratio exceeds ``max_noise`` the breakout is skipped
    (choppy market filter). ``exit_mode``:
      * ``next_open``: position is closed at the next bar's open (intraday style);
        the EXIT signal is emitted on the entry bar with meta['exit_next_open']=1.
      * ``signal_only``: only entries are emitted; exits are left to a trailing stop.
    """
    if exit_mode not in ("next_open", "signal_only"):
        raise ValueError("exit_mode must be 'next_open' or 'signal_only'")
    o, h, l, c, _ = _cols(bars)
    nr = noise_ratio(o, h, l, c, noise_period)
    out: List[Signal] = []
    for t in range(len(bars)):
        sig = Signal(t, bars[t].timestamp, "volatility_breakout", HOLD)
        if t == 0 or nr[t - 1] is None:
            sig.reason_codes.append("WARMUP")
            out.append(sig)
            continue
        prev_noise = float(nr[t - 1])  # type: ignore[arg-type]
        k_t = k if k is not None else prev_noise
        prev_range = h[t - 1] - l[t - 1]
        target = o[t] + k_t * prev_range
        sig.meta = {"k": round(k_t, 6), "target": round(target, 6), "prev_noise": round(prev_noise, 6)}
        if prev_noise > max_noise:
            sig.reason_codes.append("NOISE_FILTER_BLOCK")
        elif prev_range <= 0:
            sig.reason_codes.append("ZERO_RANGE")
        elif h[t] >= target:
            sig.action = BUY
            sig.price = target  # target = open + K*range is always >= open
            sig.reason_codes.append("BREAKOUT_ABOVE_TARGET")
            if exit_mode == "next_open":
                sig.meta["exit_next_open"] = 1.0
        else:
            sig.reason_codes.append("NO_BREAKOUT")
        out.append(sig)
    return out


# ---------------------------------------------------------------------------
# 2. Dual Momentum & Market Regime
# ---------------------------------------------------------------------------
def classify_regime(
    bars: Sequence[Bar],
    trend_period: int = 50,
    momentum_lookback: int = 20,
    vol_period: int = 20,
    max_volatility: float = 0.05,
    use_ema: bool = False,
) -> List[Optional[str]]:
    """Label each bar BULL / BEAR / CHOP / HIGH_VOL (None during warm-up).

    * BULL: close > trend MA AND absolute momentum over lookback > 0 AND vol <= cap
    * BEAR: close < trend MA AND absolute momentum < 0
    * HIGH_VOL: realized volatility above cap (and not BEAR)
    * CHOP: everything else
    """
    c = [b.close for b in bars]
    ma = ema(c, trend_period) if use_ema else sma(c, trend_period)
    vol = realized_volatility(c, vol_period)
    out: List[Optional[str]] = []
    for t in range(len(bars)):
        if ma[t] is None or vol[t] is None or t < momentum_lookback:
            out.append(None)
            continue
        mom = c[t] / c[t - momentum_lookback] - 1.0
        if c[t] > ma[t] and mom > 0 and vol[t] <= max_volatility:  # type: ignore[operator]
            out.append("BULL")
        elif c[t] < ma[t] and mom < 0:  # type: ignore[operator]
            out.append("BEAR")
        elif vol[t] > max_volatility:  # type: ignore[operator]
            out.append("HIGH_VOL")
        else:
            out.append("CHOP")
    return out


def dual_momentum_regime(bars: Sequence[Bar], **kwargs) -> List[Signal]:
    """Enter (BUY) on the bar the regime turns BULL; EXIT when it leaves BULL."""
    regimes = classify_regime(bars, **kwargs)
    out: List[Signal] = []
    in_pos = False
    for t in range(len(bars)):
        r = regimes[t]
        sig = Signal(t, bars[t].timestamp, "dual_momentum_regime", HOLD, price=bars[t].close, regime=r)
        if r is None:
            sig.reason_codes.append("WARMUP")
        elif r == "BULL" and not in_pos:
            sig.action, in_pos = BUY, True
            sig.reason_codes.append("REGIME_TURNED_BULL")
        elif r != "BULL" and in_pos:
            sig.action, in_pos = EXIT, False
            sig.reason_codes.append(f"REGIME_LEFT_BULL_TO_{r}")
        elif r == "BULL":
            sig.reason_codes.append("HOLD_BULL")
        else:
            sig.reason_codes.append(f"FLAT_{r}")
        out.append(sig)
    return out


# ---------------------------------------------------------------------------
# 3. VWAP + RSI(14) Mean Reversion with volume confirmation
# ---------------------------------------------------------------------------
def vwap_rsi_mean_reversion(
    bars: Sequence[Bar],
    vwap_period: int = 20,
    rsi_period: int = 14,
    rsi_entry: float = 30.0,
    rsi_exit: float = 55.0,
    dip_pct: float = 0.01,
    volume_period: int = 20,
    volume_mult: float = 1.2,
    atr_period: int = 14,
    atr_stop_mult: float = 1.5,
    max_hold_bars: int = 10,
) -> List[Signal]:
    """Buy oversold dips below rolling VWAP confirmed by above-average volume.

    Entry: close < VWAP*(1-dip_pct) AND RSI < rsi_entry AND volume > volume_mult*SMA(volume).
    Exit: close >= VWAP OR RSI >= rsi_exit OR close <= stop OR held >= max_hold_bars.
    Stop (invalidation) = entry close - atr_stop_mult * ATR, fixed at entry.
    Signals are evaluated on closes; the backtester fills at the next bar open.
    """
    _, h, l, c, v = _cols(bars)
    vw = vwap(h, l, c, v, period=vwap_period)
    rs = rsi(c, rsi_period)
    vs = sma(v, volume_period)
    at = atr(h, l, c, atr_period)
    out: List[Signal] = []
    in_pos = False
    stop: Optional[float] = None
    entry_idx = -1
    for t in range(len(bars)):
        sig = Signal(t, bars[t].timestamp, "vwap_rsi_mean_reversion", HOLD, price=c[t])
        if None in (vw[t], rs[t], vs[t], at[t]):
            sig.reason_codes.append("WARMUP")
            out.append(sig)
            continue
        if in_pos:
            held = t - entry_idx
            if c[t] <= stop:  # type: ignore[operator]
                sig.action, sig.reason_codes = EXIT, ["INVALIDATION_STOP_HIT"]
            elif c[t] >= vw[t]:  # type: ignore[operator]
                sig.action, sig.reason_codes = EXIT, ["REVERTED_TO_VWAP"]
            elif rs[t] >= rsi_exit:  # type: ignore[operator]
                sig.action, sig.reason_codes = EXIT, ["RSI_NORMALIZED"]
            elif held >= max_hold_bars:
                sig.action, sig.reason_codes = EXIT, ["TIME_STOP"]
            else:
                sig.reason_codes = ["HOLD_POSITION"]
            if sig.action == EXIT:
                in_pos, stop = False, None
            sig.stop = stop
        else:
            below = c[t] < vw[t] * (1.0 - dip_pct)  # type: ignore[operator]
            oversold = rs[t] < rsi_entry  # type: ignore[operator]
            vol_ok = vs[t] > 0 and v[t] > volume_mult * vs[t]  # type: ignore[operator]
            sig.meta = {"vwap": round(vw[t], 6), "rsi": round(rs[t], 4)}  # type: ignore[arg-type]
            if below and oversold and vol_ok:
                in_pos, entry_idx = True, t
                stop = c[t] - atr_stop_mult * at[t]  # type: ignore[operator]
                sig.action = BUY
                sig.stop = stop
                sig.reason_codes = ["BELOW_VWAP", "RSI_OVERSOLD", "VOLUME_CONFIRMED"]
            else:
                if not below:
                    sig.reason_codes.append("NOT_BELOW_VWAP")
                if not oversold:
                    sig.reason_codes.append("RSI_NOT_OVERSOLD")
                if not vol_ok:
                    sig.reason_codes.append("VOLUME_NOT_CONFIRMED")
        out.append(sig)
    return out


# ---------------------------------------------------------------------------
# 4. ATR Trailing Stop & Chandelier Exit
# ---------------------------------------------------------------------------
def chandelier_exit(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float],
    period: int = 22, multiplier: float = 3.0,
) -> List[Optional[float]]:
    """Long chandelier exit: highest high over ``period`` bars - multiplier * ATR(period)."""
    at = atr(highs, lows, closes, period)
    out: List[Optional[float]] = [None] * len(closes)
    for t in range(len(closes)):
        if at[t] is None or t < period - 1:
            continue
        hh = max(highs[t - period + 1 : t + 1])
        out[t] = hh - multiplier * at[t]  # type: ignore[operator]
    return out


def atr_chandelier_trailing_stop(
    bars: Sequence[Bar],
    period: int = 22,
    multiplier: float = 3.0,
    entry_ma_period: int = 20,
) -> List[Signal]:
    """Trend entry (close crosses above SMA) managed by a ratcheting chandelier stop.

    The trailing stop only moves up while in a position:
        stop[t] = max(stop[t-1], chandelier[t]).
    EXIT when close < stop. The stop level is reported in ``Signal.stop``.
    """
    _, h, l, c, _ = _cols(bars)
    ch = chandelier_exit(h, l, c, period, multiplier)
    ma = sma(c, entry_ma_period)
    out: List[Signal] = []
    in_pos = False
    stop: Optional[float] = None
    for t in range(len(bars)):
        sig = Signal(t, bars[t].timestamp, "atr_chandelier_trailing_stop", HOLD, price=c[t])
        if ch[t] is None or ma[t] is None or (t > 0 and ma[t - 1] is None):
            sig.reason_codes.append("WARMUP")
            out.append(sig)
            continue
        if in_pos:
            stop = max(stop, ch[t])  # type: ignore[type-var, arg-type]
            if c[t] < stop:  # type: ignore[operator]
                sig.action, in_pos = EXIT, False
                sig.reason_codes.append("TRAILING_STOP_HIT")
                sig.stop = stop
                stop = None
            else:
                sig.reason_codes.append("TRAIL_HOLD")
                sig.stop = stop
        else:
            crossed = t > 0 and c[t] > ma[t] and c[t - 1] <= ma[t - 1]  # type: ignore[operator]
            if crossed and c[t] > ch[t]:  # type: ignore[operator]
                sig.action, in_pos = BUY, True
                stop = ch[t]
                sig.stop = stop
                sig.reason_codes.append("MA_CROSS_UP")
            else:
                sig.reason_codes.append("NO_ENTRY")
        out.append(sig)
    return out


STRATEGIES = {
    "volatility_breakout": volatility_breakout,
    "dual_momentum_regime": dual_momentum_regime,
    "vwap_rsi_mean_reversion": vwap_rsi_mean_reversion,
    "atr_chandelier_trailing_stop": atr_chandelier_trailing_stop,
}
