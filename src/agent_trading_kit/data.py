"""OHLCV loading helpers (standard library only)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Bar:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


def validate_bars(bars: List[Bar]) -> None:
    for i, b in enumerate(bars):
        if b.high < b.low:
            raise ValueError(f"bar {i}: high < low")
        if b.high < max(b.open, b.close) - 1e-9 or b.low > min(b.open, b.close) + 1e-9:
            raise ValueError(f"bar {i}: open/close outside [low, high]")
        if min(b.open, b.high, b.low, b.close) <= 0:
            raise ValueError(f"bar {i}: non-positive price")
        if b.volume < 0:
            raise ValueError(f"bar {i}: negative volume")


def load_ohlcv_csv(path: str) -> List[Bar]:
    """Load CSV with header timestamp,open,high,low,close,volume.

    Lines starting with '#' (e.g. the SYNTHETIC EXAMPLE DATA label) are skipped.
    """
    bars: List[Bar] = []
    with open(path, newline="", encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    for row in reader:
        bars.append(
            Bar(
                timestamp=row["timestamp"].strip(),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
            )
        )
    validate_bars(bars)
    return bars
