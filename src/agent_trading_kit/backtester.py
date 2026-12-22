"""Deterministic long-only paper-trading backtest harness with fees and slippage.

Results are simulations on whatever data is supplied. The bundled datasets are
SYNTHETIC EXAMPLE DATA; simulated results never guarantee future returns.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

from .data import Bar
from .risk import RiskConfig, RiskGuardrail, OrderProposal, fixed_fractional_size
from .strategies import STRATEGIES, BUY, EXIT, Signal


@dataclass(frozen=True)
class CostModel:
    """Per-side proportional costs."""
    buy_fee: float = 0.0005
    sell_fee: float = 0.0005
    sell_tax: float = 0.0
    slippage: float = 0.0005
    name: str = "custom"


# Illustrative defaults; verify current exchange/broker schedules before use.
COST_MODELS: Dict[str, CostModel] = {
    # Upbit KRW market standard order 0.05% per side (as published by Upbit)
    "upbit_krw": CostModel(0.0005, 0.0005, 0.0, 0.0005, "upbit_krw"),
    # Binance spot regular user 0.10% per side
    "binance_spot": CostModel(0.001, 0.001, 0.0, 0.0005, "binance_spot"),
    # KRX: broker commission varies (illustrative 0.015%/side) + 2026 sell-side
    # securities transaction tax incl. special tax 0.20% (KOSPI/KOSDAQ)
    "krx": CostModel(0.00015, 0.00015, 0.0020, 0.0005, "krx"),
    # US stocks: many brokers commission-free; small regulatory sell fees ignored
    "us_stock": CostModel(0.0, 0.0, 0.0, 0.0005, "us_stock"),
}


@dataclass
class Trade:
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    return_pct: float
    exit_reason: str


@dataclass
class BacktestResult:
    strategy: str
    cost_model: str
    bars: int
    initial_equity: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    trades: int
    win_rate_pct: Optional[float]
    total_fees: float
    rejected_orders: int
    risk_events: List[str] = field(default_factory=list)
    trade_log: List[Trade] = field(default_factory=list)
    data_label: str = ""

    def to_dict(self, include_trades: bool = True) -> Dict:
        d = asdict(self)
        if not include_trades:
            d.pop("trade_log")
        return d


def _epoch(ts: str, i: int) -> float:
    return float(i) * 86400.0  # one bar per day; deterministic


def run_backtest(
    bars: Sequence[Bar],
    strategy: str = "volatility_breakout",
    cost: CostModel = COST_MODELS["upbit_krw"],
    initial_equity: float = 10_000_000.0,
    risk: Optional[RiskConfig] = None,
    strategy_params: Optional[Dict] = None,
    use_risk_sizing: bool = True,
    fallback_stop_pct: float = 0.05,
    data_label: str = "",
) -> BacktestResult:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    if len(bars) < 2:
        raise ValueError("need at least 2 bars")
    cfg = risk or RiskConfig(cooldown_seconds=0.0)
    signals: List[Signal] = STRATEGIES[strategy](bars, **(strategy_params or {}))
    guard = RiskGuardrail(cfg, initial_equity)

    cash = initial_equity
    qty = 0.0
    entry_cost = 0.0
    entry_price = 0.0
    entry_time = ""
    fees_paid = 0.0
    trades: List[Trade] = []
    equity_curve: List[float] = []
    rejected = 0
    events: List[str] = []
    pending_exit_next_open = False
    pending_entry: Optional[Signal] = None
    pending_close: Optional[str] = None
    order_seq = 0

    def equity_at(price: float) -> float:
        return cash + qty * price

    def buy(i: int, raw_price: float, stop: Optional[float], ts_label: str) -> None:
        nonlocal cash, qty, entry_cost, entry_price, entry_time, fees_paid, rejected, order_seq
        fill = raw_price * (1.0 + cost.slippage)
        eq = equity_at(raw_price)
        stp = stop if (stop is not None and 0 < stop < fill) else fill * (1.0 - fallback_stop_pct)
        if use_risk_sizing:
            q = fixed_fractional_size(eq, cfg.max_risk_per_trade_pct, fill, stp)
        else:
            q = eq / fill
        q = min(q, eq * cfg.max_position_pct / (fill * (1.0 + cost.buy_fee)), cash / (fill * (1.0 + cost.buy_fee)))
        if q <= 0:
            return
        order_seq += 1
        dec = guard.check_order(OrderProposal(strategy, "BUY", q, fill, stp, f"bt-{order_seq}", _epoch(ts_label, i)))
        if not dec.allowed:
            rejected += 1
            return
        fee = q * fill * cost.buy_fee
        cash -= q * fill + fee
        fees_paid += fee
        qty, entry_cost, entry_price, entry_time = q, q * fill + fee, fill, ts_label
        guard.record_fill(strategy, "BUY")

    def sell(i: int, raw_price: float, reason: str, ts_label: str) -> None:
        nonlocal cash, qty, fees_paid, rejected, order_seq
        if qty <= 0:
            return
        fill = raw_price * (1.0 - cost.slippage)
        order_seq += 1
        dec = guard.check_order(OrderProposal(strategy, "SELL", qty, fill, None, f"bt-{order_seq}", _epoch(ts_label, i)))
        if not dec.allowed:
            rejected += 1
            return
        fee = qty * fill * (cost.sell_fee + cost.sell_tax)
        proceeds = qty * fill - fee
        fees_paid += fee
        pnl = proceeds - entry_cost
        trades.append(Trade(entry_time, ts_label, entry_price, fill, qty, pnl,
                            pnl / entry_cost * 100.0 if entry_cost else 0.0, reason))
        cash += proceeds
        qty = 0.0
        guard.record_fill(strategy, "SELL")

    intraday = strategy == "volatility_breakout"
    prev_halt = (False, False)
    for i, bar in enumerate(bars):
        guard.start_day(bar.timestamp[:10])
        sig = signals[i]

        # 1) execute orders scheduled from the previous close at this bar's open
        if qty > 0 and (pending_exit_next_open or pending_close):
            sell(i, bar.open, "NEXT_OPEN_EXIT" if pending_exit_next_open else (pending_close or "EXIT"), bar.timestamp)
        pending_exit_next_open = False
        pending_close = None
        if qty == 0 and pending_entry is not None:
            buy(i, bar.open, pending_entry.stop, bar.timestamp)
        pending_entry = None

        # 2) strategy logic on this bar
        if intraday:
            if sig.action == BUY and qty == 0:
                buy(i, sig.price or bar.open, None, bar.timestamp)
                if qty > 0:
                    pending_exit_next_open = sig.meta.get("exit_next_open") == 1.0
        else:
            if sig.action == BUY and qty == 0:
                pending_entry = sig
            elif sig.action == EXIT and qty > 0:
                pending_close = sig.reason_codes[0] if sig.reason_codes else "EXIT"

        eq = equity_at(bar.close)
        guard.update_equity(eq)
        equity_curve.append(eq)
        state = (guard.daily_halted, guard.drawdown_halted)
        if state[0] and not prev_halt[0]:
            events.append(f"{bar.timestamp}: DAILY_LOSS_HALT")
        if state[1] and not prev_halt[1]:
            events.append(f"{bar.timestamp}: MAX_DRAWDOWN_HALT")
        prev_halt = state

    if qty > 0:
        last = bars[-1]
        # force close at final close for accounting (bypasses cooldown)
        guard.last_order_ts.clear()
        sell(len(bars) - 1, last.close, "END_OF_DATA", last.timestamp)
        equity_curve[-1] = cash

    peak = equity_curve[0]
    mdd = 0.0
    for e in equity_curve:
        peak = max(peak, e)
        mdd = max(mdd, (peak - e) / peak if peak > 0 else 0.0)
    wins = sum(1 for t in trades if t.pnl > 0)
    final = equity_curve[-1]
    return BacktestResult(
        strategy=strategy,
        cost_model=cost.name,
        bars=len(bars),
        initial_equity=initial_equity,
        final_equity=round(final, 2),
        total_return_pct=round((final / initial_equity - 1.0) * 100.0, 4),
        max_drawdown_pct=round(mdd * 100.0, 4),
        trades=len(trades),
        win_rate_pct=round(wins / len(trades) * 100.0, 2) if trades else None,
        total_fees=round(fees_paid, 2),
        rejected_orders=rejected,
        risk_events=events,
        trade_log=trades,
        data_label=data_label,
    )
