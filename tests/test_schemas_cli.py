import json
import os
import subprocess
import sys
import pytest
from agent_trading_kit.schema_check import validate, parse_llm_gate, gate_allows_entry
from agent_trading_kit.backtester import run_backtest, COST_MODELS
from agent_trading_kit.data import load_ohlcv_csv
from agent_trading_kit.strategies import STRATEGIES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BTC = os.path.join(ROOT, "data", "example_btc_krw_synthetic.csv")
KRX = os.path.join(ROOT, "data", "example_krx_stock_synthetic.csv")

def load(name):
    with open(os.path.join(ROOT, "schemas", name), encoding="utf-8") as fh:
        return json.load(fh)

def test_tools_schema_is_valid_json_with_five_tools():
    doc = load("trading_tools_mcp.json")
    names = [t["name"] for t in doc["tools"]]
    assert names == ["get_market_regime", "evaluate_strategy_signal", "compute_position_size",
                     "check_risk_guardrails", "submit_paper_order"]
    for t in doc["tools"]:
        assert t["inputSchema"] == t["input_schema"] == t["parameters"]
        assert t["inputSchema"]["type"] == "object"
        assert t["inputSchema"]["additionalProperties"] is False
        for r in t["inputSchema"]["required"]:
            assert r in t["inputSchema"]["properties"]

def test_tool_inputs_validate():
    doc = load("trading_tools_mcp.json")
    size = next(t for t in doc["tools"] if t["name"] == "compute_position_size")["inputSchema"]
    assert validate({"equity": 1000, "entry": 100, "stop": 95}, size) == []
    assert validate({"equity": 1000, "entry": 100}, size)
    assert validate({"equity": 1000, "entry": 100, "stop": 95, "risk_per_trade": 0.5}, size)
    paper = next(t for t in doc["tools"] if t["name"] == "submit_paper_order")["inputSchema"]
    good = {"symbol": "BTC", "side": "BUY", "order_type": "MARKET", "quantity": 1,
            "idempotency_key": "abcd1234", "mode": "paper"}
    assert validate(good, paper) == []
    assert validate(dict(good, mode="live"), paper)

GOOD = {"action": "ALLOW", "confidence": 0.8, "regime": "RISK_ON", "invalidation_price": 95.0,
        "reason_codes": ["NO_MATERIAL_NEWS"], "risk_flags": []}

def test_decision_schema_accepts_good():
    assert validate(GOOD, load("trade_decision_output.schema.json")) == []

BAD_CASES = [
    dict(GOOD, action="BUY"),
    dict(GOOD, confidence=1.5),
    dict(GOOD, quantity=100),
    dict(GOOD, disable_stop=True),
    dict(GOOD, reason_codes=[]),
    dict(GOOD, reason_codes=["MADE_UP"]),
    dict(GOOD, risk_flags=["HIGH_VOLATILITY", "HIGH_VOLATILITY"]),
    {k: v for k, v in GOOD.items() if k != "regime"},
    dict(GOOD, invalidation_price=-1),
]

def test_decision_schema_rejects_bad():
    sch = load("trade_decision_output.schema.json")
    for case in BAD_CASES:
        assert validate(case, sch), case

def test_llm_gate_fails_closed():
    sch = load("trade_decision_output.schema.json")
    assert parse_llm_gate("not json", sch)["action"] == "VETO"
    assert parse_llm_gate(json.dumps(dict(GOOD, quantity=5)), sch)["action"] == "VETO"
    assert gate_allows_entry(parse_llm_gate(json.dumps(GOOD), sch))
    assert not gate_allows_entry(parse_llm_gate(json.dumps(dict(GOOD, confidence=0.3)), sch))
    assert not gate_allows_entry(parse_llm_gate(json.dumps(dict(GOOD, regime="EVENT_RISK")), sch))
    assert not gate_allows_entry(parse_llm_gate(json.dumps(dict(GOOD, risk_flags=["PROMPT_INJECTION_SUSPECTED"])), sch))
    assert not gate_allows_entry(parse_llm_gate(json.dumps(dict(GOOD, action="VETO")), sch))

def run_cli(*args):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    return subprocess.run([sys.executable, "-m", "agent_trading_kit", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True)

def test_cli_backtest_all_strategies():
    for strat in STRATEGIES:
        for data, costs in ((BTC, "upbit_krw"), (KRX, "krx")):
            r = run_cli("backtest", "--data", data, "--strategy", strat, "--costs", costs, "--trades")
            assert r.returncode == 0, r.stderr
            out = json.loads(r.stdout)
            assert "SYNTHETIC" in out["data_label"]
            assert out["trades"] == len(out["trade_log"])
            assert out["final_equity"] > 0

def test_cli_signals_and_size():
    r = run_cli("signals", "--data", BTC, "--strategy", "dual_momentum_regime", "--last", "3")
    assert r.returncode == 0 and len(json.loads(r.stdout)["signals"]) == 3
    r = run_cli("size", "--equity", "10000", "--entry", "100", "--stop", "95")
    assert r.returncode == 0 and json.loads(r.stdout)["quantity"] == pytest.approx(20)

def test_cli_bad_strategy_fails():
    assert run_cli("backtest", "--data", BTC, "--strategy", "nope").returncode != 0

def test_backtest_deterministic_and_costs_reduce_equity():
    bars = load_ohlcv_csv(BTC)
    a = run_backtest(bars, "volatility_breakout").to_dict()
    b = run_backtest(bars, "volatility_breakout").to_dict()
    assert a == b
    free = run_backtest(bars, "volatility_breakout", COST_MODELS["us_stock"])
    costly = run_backtest(bars, "volatility_breakout", COST_MODELS["binance_spot"])
    assert costly.final_equity < free.final_equity
    assert costly.total_fees > 0

def test_backtest_unknown_strategy():
    with pytest.raises(ValueError):
        run_backtest(load_ohlcv_csv(BTC), "nope")

def test_loader_rejects_bad_bars(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("timestamp,open,high,low,close,volume\n2026-01-01,10,9,8,9,1\n")
    with pytest.raises(ValueError):
        load_ohlcv_csv(str(p))
