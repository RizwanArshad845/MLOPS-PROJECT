"""Write the latest 168-hour live window for the API's snapshot fallback.

    python -m src.serving.publish_snapshot --out snapshot

Run hourly by .github/workflows/live-snapshot.yml, which publishes the folder to the `live-data` branch
(see src/serving/live.py for why the API needs it).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.serving.live import window_from_open_meteo
from src.utils.common import load_params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("snapshot"))
    args = ap.parse_args()

    p = load_params()
    length = p["patchtst"]["context_length"]
    window = window_from_open_meteo(p, length)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "window.csv", "w", encoding="utf-8", newline="\n") as f:
        window.to_csv(f, index_label="timestamp", date_format="%Y-%m-%dT%H:%M:%SZ")
    meta = {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "first_hour": window.index[0].isoformat(), "last_hour": window.index[-1].isoformat(),
            "rows": len(window), "source": "open-meteo (forecast + air-quality, past_days=9)"}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
