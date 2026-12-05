"""Lightweight input-drift detection for the serving API (numpy only, no Evidently at request time).

Reference = per-channel decile bins of the PatchTST training period, overall and per calendar month
(Lahore's winter smog season would otherwise always look like "drift" against the yearly mix).
Each request window is scored with the Population Stability Index (PSI) against the reference for
its month (or the overall one when the window has no timestamps):
    PSI < 0.1 stable | 0.1-0.25 moderate shift | > 0.25 significant drift.

DVC stage `reference_stats` runs `python -m src.monitoring.drift` -> reports/reference_stats.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.patchtst_pyfunc import CHANNELS
from src.utils.common import PROCESSED, REPORTS, get_logger, load_params

REFERENCE_PATH = REPORTS / "reference_stats.json"
PSI_THRESHOLD = 0.25
N_BINS = 10
_EPS = 1e-4
log = get_logger("drift")


def _channel_bins(train: pd.DataFrame, channels) -> dict:
    ref = {}
    for ch in channels:
        x = train[ch].dropna().to_numpy(float)
        # interior quantile edges; outer bins are open-ended so live values never fall outside
        edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
        ref[ch] = {"edges": edges.round(6).tolist(), "probs": (counts / counts.sum()).round(6).tolist(),
                   "mean": round(float(x.mean()), 6), "std": round(float(x.std()), 6)}
    return ref


def build_reference(series: pd.DataFrame, train_end: pd.Timestamp, channels=CHANNELS) -> dict:
    train = series.loc[series.index <= train_end, channels]
    return {"all": _channel_bins(train, channels),
            "by_month": {str(m): _channel_bins(g, channels) for m, g in train.groupby(train.index.month)}}


def reference_for(reference: dict, window: pd.DataFrame) -> dict:
    """Month-matched reference for timestamped windows (majority month), else the overall one."""
    if isinstance(window.index, pd.DatetimeIndex) and len(window):
        month = str(int(pd.Series(window.index.month).mode()[0]))
        if month in reference.get("by_month", {}):
            return reference["by_month"][month]
    return reference["all"]


def psi(ref: dict, values) -> float:
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan")
    edges, expected = np.asarray(ref["edges"]), np.asarray(ref["probs"])
    actual = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / x.size
    e, a = np.clip(expected, _EPS, None), np.clip(actual, _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def score_window(reference: dict, window: pd.DataFrame) -> dict[str, float]:
    ref = reference_for(reference, window)
    return {ch: round(psi(ref[ch], window[ch]), 4) for ch in ref if ch in window}


def load_reference(path: Path = REFERENCE_PATH) -> dict | None:
    if not path.exists():
        log.warning("reference stats %s missing - drift scoring disabled", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    p = load_params()
    series = pd.read_parquet(PROCESSED / "series.parquet")
    ref = build_reference(series, pd.Timestamp(p["split"]["train_end"], tz="UTC"))
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": byte-identical on Windows and Linux so the DVC lock hash matches after clone
    with open(REFERENCE_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(ref, f, indent=2)
        f.write("\n")
    log.info("wrote %s (%d channels)", REFERENCE_PATH, len(ref["all"]))


if __name__ == "__main__":
    main()
