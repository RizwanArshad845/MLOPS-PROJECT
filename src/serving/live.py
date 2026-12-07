"""Build the latest 168-hour input window for /predict/live.

Primary source: Open-Meteo's live APIs (free, no key), with the same variables and the same
`series_from_frames` transform as training, so live inputs match the training features exactly. The
archive API used for training lags ~5 days, so live data comes from the forecast + air-quality
endpoints with `past_days`.

Fallback: Open-Meteo rate-limits per IP and free cloud hosts share egress IPs, so the daily quota is
often exhausted before we make a single call (HTTP 429). The hourly GitHub Actions job
`.github/workflows/live-snapshot.yml` builds the same window from GitHub's runners and publishes it
to the `live-data` branch; the API reads that snapshot when Open-Meteo fails, as long as it is fresh.
"""
from __future__ import annotations

import io
import os
import time

import pandas as pd
import requests

from src.features.build_features import series_from_frames
from src.ingest.aqi import OPENMETEO_AQ
from src.models.patchtst_pyfunc import CHANNELS
from src.utils.common import get_logger

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SNAPSHOT_URL = os.getenv("LIVE_SNAPSHOT_URL",
                         "https://raw.githubusercontent.com/RizwanArshad845/MLOPS-PROJECT/live-data/window.csv")
SNAPSHOT_MAX_AGE = pd.Timedelta(hours=24)  # GitHub delays/skips hourly crons (seen: ~8 h gaps); older = not "live"
CACHE_TTL_S = 600  # upstream data is hourly; don't hit Open-Meteo on every request
LIVE_TIMEOUT_S = 15  # an API request must fail fast (502), not sit in the ingest retry/backoff loop
_cache: dict = {}
log = get_logger("live")


def _get(url: str, params: dict) -> dict:
    """One quick attempt: unlike the ingest session (6 retries, 60 s timeouts) a request must not hang."""
    r = requests.get(url, params=params, timeout=LIVE_TIMEOUT_S, headers={"User-Agent": "smogcast-mlops/1.0"})
    if r.status_code != 200:
        raise RuntimeError(f"Open-Meteo HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


def _hourly_frame(js: dict, cols: list[str]) -> pd.DataFrame:
    h = js.get("hourly") or {}
    if not h.get("time"):
        raise RuntimeError("Open-Meteo returned no hourly data")
    df = pd.DataFrame({c: h[c] for c in cols})
    df.insert(0, "timestamp", pd.to_datetime(h["time"], utc=True))
    return df


def fetch_frames(p: dict, past_days: int = 9) -> tuple[pd.DataFrame, pd.DataFrame]:
    loc, weather_vars = p["location"], p["data"]["weather_vars"]
    common = {"latitude": loc["latitude"], "longitude": loc["longitude"], "past_days": past_days,
              "forecast_days": 1, "timezone": "UTC"}
    aq = _hourly_frame(_get(OPENMETEO_AQ, {**common, "hourly": "pm2_5"}), ["pm2_5"])
    wx = _hourly_frame(_get(FORECAST_URL, {**common, "hourly": ",".join(weather_vars)}), weather_vars)
    return aq.rename(columns={"pm2_5": "pm25"}), wx


def _last_complete(df: pd.DataFrame, length: int, now: pd.Timestamp) -> pd.DataFrame:
    window = df.loc[df.index <= now, CHANNELS].dropna().iloc[-length:]
    if len(window) < length or window.index[-1] - window.index[0] != pd.Timedelta(hours=length - 1):
        raise RuntimeError(f"data has gaps: need {length} consecutive complete hours")
    return window


def window_from_open_meteo(p: dict, length: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    aq, wx = fetch_frames(p)
    now = (now or pd.Timestamp.now(tz="UTC")).floor("h")
    return _last_complete(series_from_frames(aq, wx, p), length, now)


def window_from_snapshot(length: int, now: pd.Timestamp | None = None, url: str = SNAPSHOT_URL) -> pd.DataFrame:
    r = requests.get(url, timeout=LIVE_TIMEOUT_S)
    if r.status_code != 200:
        raise RuntimeError(f"snapshot HTTP {r.status_code}")
    df = pd.read_csv(io.StringIO(r.text))
    df.index = pd.to_datetime(df.pop("timestamp"), utc=True)
    now = (now or pd.Timestamp.now(tz="UTC")).floor("h")
    window = _last_complete(df, length, now)
    if now - window.index[-1] > SNAPSHOT_MAX_AGE:
        raise RuntimeError(f"snapshot is stale (last hour {window.index[-1]:%Y-%m-%d %H:%M} UTC)")
    return window


def latest_window(p: dict, length: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Last `length` consecutive complete hours up to now (UTC); index = timestamp.

    window.attrs["source"] is "open-meteo" or "hourly-snapshot".
    """
    key = (length, pd.Timestamp.now(tz="UTC").floor("h"))
    hit = _cache.get("window")
    if now is None and hit and hit[0] == key and time.monotonic() - hit[1] < CACHE_TTL_S:
        return hit[2]
    try:
        window, source = window_from_open_meteo(p, length, now), "open-meteo"
    except Exception as primary:
        log.warning("Open-Meteo failed (%s) - falling back to the hourly snapshot", primary)
        try:
            window, source = window_from_snapshot(length, now), "hourly-snapshot"
        except Exception as fallback:
            raise RuntimeError(f"{primary}; snapshot fallback: {fallback}") from fallback
    window.attrs["source"] = source
    _cache["window"] = (key, time.monotonic(), window)
    return window
