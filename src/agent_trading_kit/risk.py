"""Position sizing and a production-style risk guardrail engine (stdlib only).

Design principles
-----------------
* The guardrail is deterministic code. An LLM may *propose* an order but can never
  change sizes, limits or stops: every proposal passes through ``check_order``.
* Live trading is locked by default (``paper_only=True``). This kit ships no
  exchange connectors and cannot place real orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


# ---------------------------------------------------------------------------
# Position sizing
# ---------------------------------------------------------------------------
def fixed_fractional_size(equity: float, risk_per_trade: float, entry: float, stop: float) -> float:
    """Units such that a stop-out loses ``risk_per_trade`` fraction of equity.

    qty = equity * risk_per_trade / |entry - stop|
    """
    if equity <= 0 or entry <= 0:
        raise ValueError("equity and entry must be positive")
    if not 0 < risk_per_trade <= 1:
        raise ValueError("risk_per_trade must be in (0, 1]")
    dist = abs(entry - stop)
    if dist <= 0:
        raise ValueError("stop must differ from entry")
    return equity * risk_per_trade / dist


def volatility_target_weight(target_vol: float, realized_vol: float, max_weight: float = 1.0) -> float:
    """Portfolio weight = target_vol / realized_vol, capped at ``max_weight`` (no leverage by default)."""
    if target_vol <= 0 or realized_vol <= 0:
        raise ValueError("volatilities must be positive")
    return min(max_weight, target_vol / realized_vol)


def kelly_fraction(win_rate: float, payoff_ratio: float) -> float:
    """Kelly f* = p - (1 - p) / b, floored at 0. ``payoff_ratio`` b = avg win / avg loss."""
    if not 0 <= win_rate <= 1:
        raise ValueError("win_rate must be in [0, 1]")
    if payoff_ratio <= 0:
        raise ValueError("payoff_ratio must be positive")
    return max(0.0, win_rate - (1.0 - win_rate) / payoff_ratio)


def compute_position_size(
    equity: float,
    entry: float,
    stop: float,
    risk_per_trade: float = 0.01,
    target_vol: Optional[float] = None,
    realized_vol: Optional[float] = None,
    win_rate: Optional[float] = None,
    payoff_ratio: Optional[float] = None,
    kelly_multiplier: float = 0.25,
    max_position_pct: float = 0.25,
    fee_rate: float = 0.0,
) -> Dict[str, float]:
    """Combine fixed-fractional risk, volatility targeting and a fractional-Kelly cap.

    Returns the most conservative quantity among all applicable constraints, plus
    the individual caps for auditability.
    """
    if not 0 < kelly_multiplier <= 1:
        raise ValueError("kelly_multiplier must be in (0, 1]")
    caps: Dict[str, float] = {}
    caps["fixed_fractional_qty"] = fixed_fractional_size(equity, risk_per_trade, entry, stop)
    caps["max_position_qty"] = equity * max_position_pct / (entry * (1.0 + fee_rate))
    if target_vol is not None and realized_vol is not None:
        w = volatility_target_weight(target_vol, realized_vol, max_weight=max_position_pct)
        caps["vol_target_qty"] = equity * w / entry
        caps["vol_target_weight"] = w
    if win_rate is not None and payoff_ratio is not None:
        kf = kelly_fraction(win_rate, payoff_ratio)
        caps["kelly_full"] = kf
        caps["kelly_fractional"] = kf * kelly_multiplier
        caps["kelly_cap_qty"] = equity * kf * kelly_multiplier / entry
    qty_caps = [v for k, v in caps.items() if k.endswith("_qty")]
    qty = max(0.0, min(qty_caps))
    binding = min((k for k in caps if k.endswith("_qty")), key=lambda k: caps[k])
    result = {k: round(v, 10) for k, v in caps.items()}
    result.update(
        {
            "quantity": qty,
            "notional": qty * entry,
            "risk_amount": qty * abs(entry - stop),
            "binding_constraint": binding,
        }
    )
    return result


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------
@dataclass
class RiskConfig:
    max_risk_per_trade_pct: float = 0.01
    daily_loss_limit_pct: float = 0.03
    max_drawdown_halt_pct: float = 0.15
    max_open_positions: int = 3
    max_position_pct: float = 0.25
    cooldown_seconds: float = 60.0
    paper_only: bool = True
    min_confidence: float = 0.0


@dataclass
class OrderProposal:
    symbol: str
    side: str  # BUY / SELL
    quantity: float
    price: float
    stop_price: Optional[float]
    idempotency_key: str
    timestamp: float  # epoch seconds
    mode: str = "paper"  # paper / live
    confidence: Optional[float] = None


@dataclass
class RiskDecision:
    allowed: bool
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"allowed": self.allowed, "reasons": list(self.reasons)}


class RiskGuardrail:
    """Stateful pre-trade risk checks and circuit breakers."""

    def __init__(self, config: Optional[RiskConfig] = None, starting_equity: float = 0.0):
        self.config = config or RiskConfig()
        self.equity = float(starting_equity)
        self.peak_equity = float(starting_equity)
        self.day_start_equity = float(starting_equity)
        self.current_day: Optional[str] = None
        self.open_positions: Set[str] = set()
        self.seen_keys: Set[str] = set()
        self.last_order_ts: Dict[str, float] = {}
        self.daily_halted = False
        self.drawdown_halted = False

    # -- state updates -------------------------------------------------------
    def start_day(self, day: str) -> None:
        """Reset the daily loss circuit breaker at the start of a new trading day."""
        if day != self.current_day:
            self.current_day = day
            self.day_start_equity = self.equity
            self.daily_halted = False

    def update_equity(self, equity: float) -> None:
        self.equity = float(equity)
        self.peak_equity = max(self.peak_equity, self.equity)
        if self.day_start_equity > 0:
            day_loss = (self.day_start_equity - self.equity) / self.day_start_equity
            if day_loss >= self.config.daily_loss_limit_pct:
                self.daily_halted = True
        if self.peak_equity > 0:
            dd = (self.peak_equity - self.equity) / self.peak_equity
            if dd >= self.config.max_drawdown_halt_pct:
                self.drawdown_halted = True

    def reset_drawdown_halt(self) -> None:
        """Manual operator reset after review. Never called automatically."""
        self.drawdown_halted = False
        self.peak_equity = self.equity

    def record_fill(self, symbol: str, side: str) -> None:
        if side.upper() == "BUY":
            self.open_positions.add(symbol)
        elif side.upper() == "SELL":
            self.open_positions.discard(symbol)

    # -- checks --------------------------------------------------------------
    def check_order(self, order: OrderProposal) -> RiskDecision:
        cfg = self.config
        reasons: List[str] = []
        side = order.side.upper()
        if side not in ("BUY", "SELL"):
            reasons.append("INVALID_SIDE")
        if order.mode != "paper" and cfg.paper_only:
            reasons.append("PAPER_ONLY_LOCK")
        if not order.idempotency_key:
            reasons.append("MISSING_IDEMPOTENCY_KEY")
        elif order.idempotency_key in self.seen_keys:
            reasons.append("DUPLICATE_IDEMPOTENCY_KEY")
        if not (order.quantity > 0) or math.isnan(order.quantity) or math.isinf(order.quantity):
            reasons.append("INVALID_QUANTITY")
        if not (order.price > 0) or math.isnan(order.price):
            reasons.append("INVALID_PRICE")

        if side == "BUY":
            if self.drawdown_halted:
                reasons.append("MAX_DRAWDOWN_HALT")
            if self.daily_halted:
                reasons.append("DAILY_LOSS_HALT")
            if order.stop_price is None:
                reasons.append("MISSING_STOP")
            elif order.stop_price >= order.price or order.stop_price <= 0:
                reasons.append("INVALID_STOP")
            elif self.equity > 0:
                risk = order.quantity * (order.price - order.stop_price)
                if risk > self.equity * cfg.max_risk_per_trade_pct + 1e-9:
                    reasons.append("RISK_PER_TRADE_EXCEEDED")
            if self.equity > 0 and order.quantity * order.price > self.equity * cfg.max_position_pct + 1e-9:
                reasons.append("MAX_POSITION_EXCEEDED")
            if order.symbol not in self.open_positions and len(self.open_positions) >= cfg.max_open_positions:
                reasons.append("MAX_OPEN_POSITIONS")
            if order.symbol in self.open_positions:
                reasons.append("ALREADY_IN_POSITION")
            if order.confidence is not None and order.confidence < cfg.min_confidence:
                reasons.append("LOW_CONFIDENCE")
        if side == "SELL" and order.symbol not in self.open_positions:
            reasons.append("NO_POSITION_TO_SELL")

        last = self.last_order_ts.get(order.symbol)
        if last is not None and order.timestamp - last < cfg.cooldown_seconds:
            reasons.append("COOLDOWN_ACTIVE")

        allowed = not reasons
        if allowed:
            self.seen_keys.add(order.idempotency_key)
            self.last_order_ts[order.symbol] = order.timestamp
        elif order.idempotency_key and "DUPLICATE_IDEMPOTENCY_KEY" not in reasons:
            # rejected keys are remembered too, so a retry storm cannot slip through later
            self.seen_keys.add(order.idempotency_key)
        return RiskDecision(allowed, reasons if reasons else ["OK"])
