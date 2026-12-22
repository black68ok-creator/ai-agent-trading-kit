"""Command-line interface.

  PYTHONPATH=src python -m agent_trading_kit backtest --data data/example_btc_krw_synthetic.csv \
      --strategy volatility_breakout --costs upbit_krw
  PYTHONPATH=src python -m agent_trading_kit signals --data data/example_krx_stock_synthetic.csv \
      --strategy dual_momentum_regime --last 5
  PYTHONPATH=src python -m agent_trading_kit size --equity 10000000 --entry 100000 --stop 95000
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .backtester import COST_MODELS, run_backtest
from .data import load_ohlcv_csv
from .risk import RiskConfig, compute_position_size
from .strategies import STRATEGIES


def _label(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
    return "SYNTHETIC EXAMPLE DATA - simulated results are not real market performance" if "SYNTHETIC" in first.upper() else "user-supplied data"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="agent_trading_kit", description="Paper-trading research kit (no live orders).")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backtest", help="run a deterministic paper backtest")
    b.add_argument("--data", required=True)
    b.add_argument("--strategy", default="volatility_breakout", choices=sorted(STRATEGIES))
    b.add_argument("--costs", default="upbit_krw", choices=sorted(COST_MODELS))
    b.add_argument("--equity", type=float, default=10_000_000.0)
    b.add_argument("--risk-per-trade", type=float, default=0.01)
    b.add_argument("--trades", action="store_true", help="include trade log")

    s = sub.add_parser("signals", help="print strategy signals as JSON")
    s.add_argument("--data", required=True)
    s.add_argument("--strategy", default="volatility_breakout", choices=sorted(STRATEGIES))
    s.add_argument("--last", type=int, default=10)

    z = sub.add_parser("size", help="compute a guarded position size")
    z.add_argument("--equity", type=float, required=True)
    z.add_argument("--entry", type=float, required=True)
    z.add_argument("--stop", type=float, required=True)
    z.add_argument("--risk-per-trade", type=float, default=0.01)
    z.add_argument("--target-vol", type=float)
    z.add_argument("--realized-vol", type=float)
    z.add_argument("--win-rate", type=float)
    z.add_argument("--payoff-ratio", type=float)
    z.add_argument("--kelly-multiplier", type=float, default=0.25)
    z.add_argument("--max-position-pct", type=float, default=0.25)

    a = p.parse_args(argv)
    if a.cmd == "backtest":
        bars = load_ohlcv_csv(a.data)
        res = run_backtest(
            bars, a.strategy, COST_MODELS[a.costs], a.equity,
            RiskConfig(max_risk_per_trade_pct=a.risk_per_trade, cooldown_seconds=0.0),
            data_label=_label(a.data),
        )
        print(json.dumps(res.to_dict(include_trades=a.trades), indent=2, ensure_ascii=False))
        return 0
    if a.cmd == "signals":
        bars = load_ohlcv_csv(a.data)
        sigs = STRATEGIES[a.strategy](bars)
        print(json.dumps({"data_label": _label(a.data), "signals": [x.to_dict() for x in sigs[-a.last:]]},
                         indent=2, ensure_ascii=False))
        return 0
    if a.cmd == "size":
        out = compute_position_size(
            a.equity, a.entry, a.stop, a.risk_per_trade, a.target_vol, a.realized_vol,
            a.win_rate, a.payoff_ratio, a.kelly_multiplier, a.max_position_pct,
        )
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
