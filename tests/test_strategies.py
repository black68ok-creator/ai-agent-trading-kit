import os
import pytest
from agent_trading_kit.data import Bar, load_ohlcv_csv
from agent_trading_kit.strategies import (
    volatility_breakout, dual_momentum_regime, classify_regime,
    vwap_rsi_mean_reversion, atr_chandelier_trailing_stop, chandelier_exit, STRATEGIES)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BTC = os.path.join(ROOT, "data", "example_btc_krw_synthetic.csv")
KRX = os.path.join(ROOT, "data", "example_krx_stock_synthetic.csv")

def mk(rows):
    return [Bar(f"d{i}", *r) for i, r in enumerate(rows)]

def test_datasets_labeled_synthetic():
    for p in (BTC, KRX):
        with open(p) as fh:
            assert "SYNTHETIC EXAMPLE DATA" in fh.readline()
        assert len(load_ohlcv_csv(p)) == 500

def test_breakout_triggers_on_known_bar():
    bars = mk([(100, 110, 100, 105, 1), (100, 104, 96, 102, 1), (105, 111, 104, 110, 1)])
    sig = volatility_breakout(bars, k=0.5, noise_period=2, max_noise=1.0)
    # t=2: target = 105 + 0.5*(104-96) = 109; high 111 >= 109 -> BUY at 109
    assert sig[2].action == "BUY" and sig[2].price == pytest.approx(109)
    assert sig[0].reason_codes == ["WARMUP"]

def test_breakout_no_entry_when_high_below_target():
    # target = 117 + 0.5*8 = 121; high 119 < 121 -> no entry
    bars = mk([(100, 110, 100, 105, 1), (100, 104, 96, 102, 1), (117, 119, 113, 114, 1)])
    sig = volatility_breakout(bars, k=0.5, noise_period=2, max_noise=1.0)
    assert sig[2].action == "HOLD" and sig[2].reason_codes == ["NO_BREAKOUT"]

def test_breakout_noise_filter_blocks():
    bars = mk([(100, 110, 100, 105, 1), (100, 104, 96, 102, 1), (105, 111, 104, 110, 1)])
    sig = volatility_breakout(bars, k=0.5, noise_period=2, max_noise=0.1)
    assert sig[2].action == "HOLD" and "NOISE_FILTER_BLOCK" in sig[2].reason_codes

def test_breakout_invalid_exit_mode():
    with pytest.raises(ValueError):
        volatility_breakout(mk([(1, 1, 1, 1, 1)]), exit_mode="x")

def test_regime_bull_on_uptrend_and_bear_on_downtrend():
    up = mk([(p, p + 1, p - 1, p, 1) for p in [100 * 1.01 ** i for i in range(80)]])
    dn = mk([(p, p + 1, p - 1, p, 1) for p in [100 * 0.99 ** i for i in range(80)]])
    assert classify_regime(up)[-1] == "BULL"
    assert classify_regime(dn)[-1] == "BEAR"

def test_dual_momentum_enters_and_exits():
    bars = load_ohlcv_csv(BTC)
    sig = dual_momentum_regime(bars)
    actions = [s.action for s in sig]
    assert "BUY" in actions and "EXIT" in actions
    # never two BUYs without EXIT between
    pos = False
    for a in actions:
        if a == "BUY":
            assert not pos; pos = True
        elif a == "EXIT":
            assert pos; pos = False

def test_mean_reversion_runs_and_has_stops_on_entries():
    for p in (BTC, KRX):
        sig = vwap_rsi_mean_reversion(load_ohlcv_csv(p), rsi_entry=40, dip_pct=0.0, volume_mult=0.8)
        buys = [s for s in sig if s.action == "BUY"]
        assert buys, "expected at least one relaxed entry on synthetic data"
        for b in buys:
            assert b.stop < b.price
            assert set(b.reason_codes) == {"BELOW_VWAP", "RSI_OVERSOLD", "VOLUME_CONFIRMED"}

def test_mean_reversion_strict_defaults_need_volume_confirmation():
    bars = load_ohlcv_csv(KRX)
    for s in vwap_rsi_mean_reversion(bars):
        if s.action == "BUY":
            assert "VOLUME_CONFIRMED" in s.reason_codes

def test_chandelier_formula():
    h = [10 + i for i in range(10)]; l = [9 + i for i in range(10)]; c = [9.5 + i for i in range(10)]
    ch = chandelier_exit(h, l, c, period=3, multiplier=2)
    from agent_trading_kit.indicators import atr
    a = atr(h, l, c, 3)
    assert ch[5] == pytest.approx(max(h[3:6]) - 2 * a[5])
    assert ch[0] is None

def test_trailing_stop_only_ratchets_up():
    bars = load_ohlcv_csv(BTC)
    sig = atr_chandelier_trailing_stop(bars)
    prev = None; in_pos = False
    for s in sig:
        if s.action == "BUY":
            in_pos = True; prev = s.stop
        elif s.action == "EXIT":
            in_pos = False; prev = None
        elif in_pos and s.stop is not None:
            assert s.stop >= prev - 1e-9
            prev = s.stop
    assert any(s.action == "BUY" for s in sig)

def test_all_strategies_aligned_and_deterministic():
    bars = load_ohlcv_csv(KRX)
    for name, fn in STRATEGIES.items():
        a = [s.to_dict() for s in fn(bars)]
        b = [s.to_dict() for s in fn(bars)]
        assert len(a) == len(bars) and a == b
