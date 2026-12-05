"""Roll the training window forward before an automated retrain.

Keeps the Phase 1 layout (test = last ~3 months, validation = 3 months before it) but ends the data
at the latest day the Open-Meteo archive has (~6 days ago). Edits params.yaml in place, preserving
comments, so `dvc repro` re-ingests fresh data and re-trains every downstream stage.

    python -m src.monitoring.roll_params [--end-date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import re

import pandas as pd

from src.utils.common import ROOT, get_logger

log = get_logger("roll_params")
PARAMS = ROOT / "params.yaml"


def rolled_dates(end: pd.Timestamp) -> dict[str, str]:
    val_end = end - pd.DateOffset(months=3)
    train_end = val_end - pd.DateOffset(months=3)
    return {"end_date": f'"{end:%Y-%m-%d}"',
            "val_end": f'"{val_end:%Y-%m-%d} 23:00"',
            "train_end": f'"{train_end:%Y-%m-%d} 23:00"'}


def apply(text: str, values: dict[str, str]) -> str:
    for key, val in values.items():
        text, n = re.subn(rf'^(\s*{key}:\s*)"[^"]*"', rf"\g<1>{val}", text, count=1, flags=re.M)
        if n != 1:
            raise ValueError(f"{key} not found in params.yaml")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-date", help="default: 6 days ago (Open-Meteo archive lag)")
    args = ap.parse_args()
    end = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp.now(tz="UTC").normalize().tz_localize(
        None) - pd.Timedelta(days=6)
    values = rolled_dates(end)
    with open(PARAMS, encoding="utf-8") as f:
        text = f.read()
    with open(PARAMS, "w", encoding="utf-8", newline="\n") as f:
        f.write(apply(text, values))
    log.info("params.yaml rolled: %s", values)


if __name__ == "__main__":
    main()
