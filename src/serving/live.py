"""Build the latest 168-hour input window from Open-Meteo's live APIs (free, no key).

Uses the same variables and the same `series_from_frames` transform as training, so live inputs
match the training features exactly. The archive API used for training lags ~5 days, so live data
comes from the forecast + air-quality endpoints with `past_days`.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from src.features.build_features import series_from_frames
from src.ingest.aqi import OPENMETEO_AQ
from src.models.patchtst_pyfunc import CHANNELS

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_TTL_S = 600  # upstream data is hourly; don't hit Open-Meteo on every request
LIVE_TIMEOUT_S = 15  # an API request must fail fast (502), not sit in the ingest retry/backoff loop
_cache: dict = {}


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


def latest_window(p: dict, length: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Last `length` consecutive complete hours up to now (UTC); index = timestamp."""
    key = (length, pd.Timestamp.now(tz="UTC").floor("h"))
    hit = _cache.get("window")
    if now is None and hit and hit[0] == key and time.monotonic() - hit[1] < CACHE_TTL_S:
        return hit[2]
    aq, wx = fetch_frames(p)
    series = series_from_frames(aq, wx, p)
    now = (now or pd.Timestamp.now(tz="UTC")).floor("h")
    window = series.loc[series.index <= now, CHANNELS].dropna().iloc[-length:]
    if len(window) < length or window.index[-1] - window.index[0] != pd.Timedelta(hours=length - 1):
        raise RuntimeError(f"live data has gaps: need {length} consecutive complete hours")
    _cache["window"] = (key, time.monotonic(), window)
    return window
