import pytest
from agent_trading_kit.risk import (
    RiskConfig, RiskGuardrail, OrderProposal, fixed_fractional_size,
    volatility_target_weight, kelly_fraction, compute_position_size)

def order(key="key-000001", side="BUY", qty=10, price=100, stop=95, ts=1000.0, symbol="BTC", mode="paper", conf=None):
    return OrderProposal(symbol, side, qty, price, stop, key, ts, mode, conf)

def test_fixed_fractional():
    assert fixed_fractional_size(10000, 0.01, 100, 95) == pytest.approx(20)
    with pytest.raises(ValueError):
        fixed_fractional_size(10000, 0.01, 100, 100)

def test_vol_target_weight_capped():
    assert volatility_target_weight(0.1, 0.2) == pytest.approx(0.5)
    assert volatility_target_weight(0.3, 0.1) == 1.0

def test_kelly():
    assert kelly_fraction(0.5, 2.0) == pytest.approx(0.25)
    assert kelly_fraction(0.3, 1.0) == 0.0  # negative edge floored

def test_compute_position_size_takes_minimum():
    r = compute_position_size(10000, 100, 95, win_rate=0.5, payoff_ratio=1.5)
    assert r["quantity"] == pytest.approx(min(r[k] for k in r if k.endswith("_qty")))
    assert r["binding_constraint"] == "kelly_cap_qty"
    assert r["risk_amount"] <= 10000 * 0.01 + 1e-9

def test_ok_order_allowed():
    g = RiskGuardrail(RiskConfig(), 10000)
    d = g.check_order(order())
    assert d.allowed and d.reasons == ["OK"]

def test_paper_only_lock_blocks_live():
    g = RiskGuardrail(RiskConfig(), 10000)
    d = g.check_order(order(mode="live"))
    assert not d.allowed and "PAPER_ONLY_LOCK" in d.reasons

def test_missing_and_invalid_stop():
    g = RiskGuardrail(RiskConfig(), 10000)
    assert "MISSING_STOP" in g.check_order(order(stop=None)).reasons
    assert "INVALID_STOP" in RiskGuardrail(RiskConfig(), 10000).check_order(order(stop=101)).reasons

def test_risk_per_trade_exceeded():
    g = RiskGuardrail(RiskConfig(max_risk_per_trade_pct=0.01), 10000)
    d = g.check_order(order(qty=30))  # 30*5 = 150 > 100
    assert "RISK_PER_TRADE_EXCEEDED" in d.reasons

def test_max_position_exceeded():
    g = RiskGuardrail(RiskConfig(max_position_pct=0.05), 10000)
    assert "MAX_POSITION_EXCEEDED" in g.check_order(order(qty=10)).reasons

def test_daily_loss_halt_blocks_buys_and_resets_next_day():
    g = RiskGuardrail(RiskConfig(daily_loss_limit_pct=0.03), 10000)
    g.start_day("2026-01-01")
    g.update_equity(9650)
    assert g.daily_halted
    assert "DAILY_LOSS_HALT" in g.check_order(order()).reasons
    g.start_day("2026-01-02")
    assert not g.daily_halted
    assert g.check_order(order(key="key-000002")).allowed

def test_daily_loss_does_not_block_protective_sell():
    g = RiskGuardrail(RiskConfig(), 10000)
    g.start_day("d1")
    g.record_fill("BTC", "BUY")
    g.update_equity(9000)
    assert g.daily_halted
    assert g.check_order(order(side="SELL", stop=None)).allowed

def test_max_drawdown_halt_requires_manual_reset():
    g = RiskGuardrail(RiskConfig(max_drawdown_halt_pct=0.15, daily_loss_limit_pct=0.99), 10000)
    g.update_equity(12000)
    g.update_equity(10100)  # -15.8% from peak
    assert g.drawdown_halted
    g.start_day("new")
    assert "MAX_DRAWDOWN_HALT" in g.check_order(order()).reasons
    g.reset_drawdown_halt()
    assert g.check_order(order(key="key-000003")).allowed

def test_max_open_positions():
    g = RiskGuardrail(RiskConfig(max_open_positions=1, cooldown_seconds=0), 10000)
    g.record_fill("ETH", "BUY")
    assert "MAX_OPEN_POSITIONS" in g.check_order(order()).reasons

def test_already_in_position_and_sell_without_position():
    g = RiskGuardrail(RiskConfig(), 10000)
    g.record_fill("BTC", "BUY")
    assert "ALREADY_IN_POSITION" in g.check_order(order()).reasons
    assert "NO_POSITION_TO_SELL" in g.check_order(order(side="SELL", symbol="ETH")).reasons

def test_cooldown():
    g = RiskGuardrail(RiskConfig(cooldown_seconds=60), 10000)
    assert g.check_order(order(ts=1000)).allowed
    g.record_fill("BTC", "BUY")
    d = g.check_order(order(key="key-000002", side="SELL", stop=None, ts=1030))
    assert "COOLDOWN_ACTIVE" in d.reasons
    assert g.check_order(order(key="key-000003", side="SELL", stop=None, ts=1061)).allowed

def test_idempotency_duplicate_rejected():
    g = RiskGuardrail(RiskConfig(cooldown_seconds=0), 10000)
    assert g.check_order(order(key="dup-key-1")).allowed
    d = g.check_order(order(key="dup-key-1", symbol="ETH"))
    assert not d.allowed and "DUPLICATE_IDEMPOTENCY_KEY" in d.reasons

def test_rejected_key_cannot_be_retried():
    g = RiskGuardrail(RiskConfig(), 10000)
    assert not g.check_order(order(key="bad-key-11", stop=None)).allowed
    assert "DUPLICATE_IDEMPOTENCY_KEY" in g.check_order(order(key="bad-key-11")).reasons

def test_missing_key_and_invalid_numbers():
    g = RiskGuardrail(RiskConfig(), 10000)
    assert "MISSING_IDEMPOTENCY_KEY" in g.check_order(order(key="")).reasons
    assert "INVALID_QUANTITY" in g.check_order(order(key="k-nan-0001", qty=float("nan"))).reasons
    assert "INVALID_SIDE" in g.check_order(order(key="k-side-001", side="HOLD")).reasons
