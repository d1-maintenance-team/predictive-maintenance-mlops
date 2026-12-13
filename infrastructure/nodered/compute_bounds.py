"""Compute per-sensor plausible bounds from NASA FD001 training data only.

Bounds are [min - 0.1 * (max - min), max + 0.1 * (max - min)] for each of the 14 useful sensors.
Never reads test_FD001.txt or RUL_FD001.txt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.common.cmapss import load_cmapss
from ml.common.labels import USEFUL_SENSORS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = ROOT / "data" / "train_FD001.txt"


def compute_bounds(train_path: str | Path = DEFAULT_TRAIN, margin: float = 0.10) -> dict[str, list[float]]:
    """Return {sensor: [low, high]} computed strictly from training rows."""
    df = load_cmapss(train_path)
    bounds: dict[str, list[float]] = {}
    for sensor in USEFUL_SENSORS:
        s_min = float(df[sensor].min())
        s_max = float(df[sensor].max())
        span = s_max - s_min
        low = round(s_min - margin * span, 4)
        high = round(s_max + margin * span, 4)
        bounds[sensor] = [low, high]
    return bounds


def format_js_const(bounds: dict[str, list[float]]) -> str:
    entries = ", ".join(f"{s}: [{lo}, {hi}]" for s, (lo, hi) in bounds.items())
    return f"const BOUNDS = {{{entries}}};"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--format", choices=["json", "js"], default="json")
    args = parser.parse_args()
    bounds = compute_bounds(args.train, margin=args.margin)
    if args.format == "js":
        print(format_js_const(bounds))
    else:
        print(json.dumps(bounds, indent=2))


if __name__ == "__main__":
    main()
