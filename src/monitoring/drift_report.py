"""Evidently data-drift report + retraining trigger.

Compares recent production inputs with the training data for the same calendar months and writes
an HTML report. When the share of drifted input channels reaches DRIFT_SHARE_THRESHOLD it fires a
GitHub `repository_dispatch` (event_type=retrain), which starts .github/workflows/drift-retrain.yml.

    python -m src.monitoring.drift_report --source live  --days 30   # Open-Meteo, what /predict/live sees
    python -m src.monitoring.drift_report --source logs              # logs/inputs.jsonl written by the API

Trigger needs GITHUB_TOKEN (repo scope / actions:write) and GITHUB_REPOSITORY=owner/repo; set DRY_RUN=1 to
only print the dispatch payload.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime

import pandas as pd
import requests

from src.models.patchtst_pyfunc import CHANNELS
from src.utils.common import PROCESSED, REPORTS, ROOT, get_logger, load_params, write_json

DRIFT_SHARE_THRESHOLD = 0.5   # retrain when at least half of the input channels drifted
OUT_DIR = REPORTS / "drift"
log = get_logger("drift_report")


def current_from_live(p: dict, days: int) -> pd.DataFrame:
    from src.features.build_features import series_from_frames
    from src.serving.live import fetch_frames

    aq, wx = fetch_frames(p, past_days=days)
    s = series_from_frames(aq, wx, p)
    return s.loc[s.index <= pd.Timestamp.now(tz="UTC"), CHANNELS].dropna()


def current_from_logs(path=ROOT / "logs" / "inputs.jsonl") -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - call the API first")
    df = pd.read_json(path, lines=True)
    if "ts" in df and df["ts"].notna().any():  # live windows overlap: keep each hour once
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.dropna(subset=["ts"]).drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    return df[CHANNELS].dropna()


def reference_for_months(p: dict, months) -> pd.DataFrame:
    s = pd.read_parquet(PROCESSED / "series.parquet")
    train = s.loc[s.index <= pd.Timestamp(p["split"]["train_end"], tz="UTC"), CHANNELS].dropna()
    same = train[train.index.month.isin(months)] if months else train
    return same if len(same) >= 24 * 14 else train  # need a reasonable sample


def run_evidently(reference: pd.DataFrame, current: pd.DataFrame, html_path) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset()]).run(current_data=current.reset_index(drop=True),
                                               reference_data=reference.reset_index(drop=True))
    snapshot.save_html(str(html_path))
    per_col = {}
    share = None
    for m in snapshot.dict()["metrics"]:
        name, val = m.get("metric_name", ""), m.get("value")
        if name.startswith("DriftedColumnsCount"):
            share = float(val["share"])
        elif name.startswith("ValueDrift(column="):
            col = name.split("column=")[1].split(",")[0].rstrip(")")
            per_col[col] = float(val)
    return {"drift_share": share, "column_scores": per_col}


def trigger_retrain(summary: dict) -> bool:
    repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
    payload = {"event_type": "retrain", "client_payload": {"reason": "data_drift", **{
        k: summary[k] for k in ("drift_share", "source", "generated_at")}}}
    if os.getenv("DRY_RUN") == "1" or not (repo and token):
        log.warning("DRY RUN (or GITHUB_REPOSITORY/GITHUB_TOKEN unset) - would POST %s", json.dumps(payload))
        return False
    r = requests.post(f"https://api.github.com/repos/{repo}/dispatches", json=payload, timeout=30,
                      headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    r.raise_for_status()
    log.info("retrain workflow dispatched on %s", repo)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["live", "logs"], default="live")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--no-trigger", action="store_true")
    args = ap.parse_args()

    p = load_params()
    current = current_from_live(p, args.days) if args.source == "live" else current_from_logs()
    if len(current) < 48:
        raise SystemExit(f"only {len(current)} current rows - not enough for a drift test")
    months = sorted(set(current.index.month)) if isinstance(current.index, pd.DatetimeIndex) else []
    reference = reference_for_months(p, months)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%MZ")
    html = OUT_DIR / f"drift_report_{stamp}.html"
    result = run_evidently(reference, current, html)
    drifted = result["drift_share"] is not None and result["drift_share"] >= DRIFT_SHARE_THRESHOLD
    summary = {"generated_at": stamp, "source": args.source, "current_rows": len(current),
               "reference_rows": len(reference), "reference_months": months, **result,
               "threshold": DRIFT_SHARE_THRESHOLD, "retrain_recommended": drifted, "report": html.name}
    summary["retrain_triggered"] = trigger_retrain(summary) if drifted and not args.no_trigger else False
    write_json(OUT_DIR / "latest.json", summary)
    log.info("drift share %.2f (threshold %.2f) -> retrain %s | %s", result["drift_share"] or 0,
             DRIFT_SHARE_THRESHOLD, drifted, html)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"drift_detected={str(drifted).lower()}\n")


if __name__ == "__main__":
    main()
