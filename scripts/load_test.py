"""Generate traffic so Prometheus/Grafana have something to show.

    python scripts/load_test.py --url http://localhost:8000 --n 60
Mixes valid manual windows (from the Dec-2024 test period), live forecasts and a few invalid requests
(422s) so latency, status-code and drift panels all populate.
"""
import argparse
import random
import time
from pathlib import Path

import pandas as pd
import requests

CHANNELS = ["aqi", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure",
            "precipitation", "wind_u", "wind_v"]
SAMPLE = Path(__file__).resolve().parents[1] / "docs" / "sample_window.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--sleep", type=float, default=0.5)
    a = ap.parse_args()
    window = pd.read_csv(SAMPLE)[CHANNELS]
    stats = {}
    for i in range(a.n):
        kind = random.choices(["manual", "live", "bad"], weights=[6, 2, 1])[0]
        if kind == "live":
            r = requests.get(f"{a.url}/predict/live", timeout=120)
        else:
            w = window.copy()
            w["aqi"] = (w["aqi"] * random.uniform(0.6, 1.4)).clip(0, 500)  # vary inputs a little
            rows = w.to_dict("records")
            if kind == "bad":
                rows = rows[:100]  # too short -> 422
            r = requests.post(f"{a.url}/predict", json={"history": rows}, timeout=60)
        stats[r.status_code] = stats.get(r.status_code, 0) + 1
        print(f"{i + 1:3d} {kind:6s} -> {r.status_code}")
        time.sleep(a.sleep)
    print("status counts:", stats)


if __name__ == "__main__":
    main()
