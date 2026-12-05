"""SmogCast inference API: PatchTST 48-hour AQI forecasts for Lahore.

    GET  /health        liveness + model info (503 until the model is loaded)
    POST /predict       forecast from a client-supplied 168-hour window
    GET  /predict/live  forecast from the latest Open-Meteo data
    GET  /drift         per-channel PSI of the most recent input window vs training data
    GET  /metrics       Prometheus metrics (latency, errors, prediction + drift gauges)

Run: uvicorn src.serving.api:app --port 8000
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict, Field

from src.models.patchtst_pyfunc import CHANNELS
from src.monitoring.drift import PSI_THRESHOLD, load_reference, score_window
from src.serving import live
from src.serving.model_loader import LoadedModel, load_model
from src.utils.common import ROOT, aqi_category, get_logger, load_params

log = get_logger("api")
PARAMS = load_params()
CONTEXT_LENGTH = PARAMS["patchtst"]["context_length"]
LOG_DIR = Path(os.getenv("LOG_DIR", ROOT / "logs"))
CATEGORY_LABELS = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy",
                   "Hazardous"]

# ---- custom Prometheus metrics (HTTP latency/count/errors come from the instrumentator) ----
PREDICTIONS = Counter("smogcast_predictions_total", "Forecasts served", ["mode"])
PREDICTION_FAILURES = Counter("smogcast_prediction_failures_total", "Failed forecasts", ["mode", "reason"])
PREDICTED_AQI = Histogram("smogcast_prediction_aqi", "Forecast AQI values (all 48 horizons)",
                          buckets=(50, 100, 150, 200, 300, 400, 500))
FORECAST_H = Gauge("smogcast_forecast_aqi", "Latest forecast AQI at a horizon", ["horizon_h"])
INFERENCE_SECONDS = Histogram("smogcast_inference_seconds", "Model forward-pass time",
                              buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
DRIFT_PSI = Gauge("smogcast_input_drift_psi", "PSI of the latest input window vs training data", ["channel"])
DRIFT_DETECTED = Gauge("smogcast_drift_detected", f"1 if any channel PSI > {PSI_THRESHOLD}")
MODEL_LOADED = Gauge("smogcast_model_loaded", "1 when the forecaster is loaded")
LIVE_SOURCE = Counter("smogcast_live_data_source_total", "Live windows by data source", ["source"])

STATE: dict = {"model": None, "reference": None, "drift": {}, "started": time.time(), "error": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["reference"] = load_reference()
    try:
        STATE["model"] = load_model()
        MODEL_LOADED.set(1)
    except Exception as e:  # keep serving /health and /metrics so the failure is visible
        STATE["error"] = repr(e)
        MODEL_LOADED.set(0)
        log.exception("model failed to load")
    yield


app = FastAPI(title="SmogCast API", version="2.0.0", lifespan=lifespan,
              description="48-hour AQI forecasts for Lahore from a PatchTST transformer.")
Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(app, include_in_schema=False)


# ---------------------------------- schemas ----------------------------------
class HourRow(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    aqi: float = Field(ge=0, le=500)
    temperature_2m: float = Field(ge=-30, le=60, description="deg C")
    relative_humidity_2m: float = Field(ge=0, le=100, description="%")
    wind_speed_10m: float = Field(ge=0, le=200, description="km/h")
    surface_pressure: float = Field(ge=800, le=1100, description="hPa")
    precipitation: float = Field(ge=0, le=300, description="mm")
    wind_u: float = Field(ge=-1, le=1, description="sin(wind direction)")
    wind_v: float = Field(ge=-1, le=1, description="cos(wind direction)")


class PredictRequest(BaseModel):
    history: list[HourRow] = Field(min_length=CONTEXT_LENGTH, max_length=24 * 60,
                                   description=f"Hourly rows, oldest first; the last {CONTEXT_LENGTH} are used")


class ForecastPoint(BaseModel):
    horizon_h: int
    timestamp: datetime | None = None
    aqi: float
    category: int
    category_label: str


class PredictResponse(BaseModel):
    model_source: str
    model_version: str
    issued_at: datetime | None = Field(None, description="last observed hour (live mode)")
    aqi_24h: float
    aqi_48h: float
    forecast: list[ForecastPoint]
    drift_psi: dict[str, float]
    drift_detected: bool
    history: list[dict] | None = Field(None, description="last 48 observed hours (live mode)")
    data_source: str | None = Field(None, description="live mode: open-meteo or hourly-snapshot")


# ---------------------------------- helpers ----------------------------------
def _model() -> LoadedModel:
    if STATE["model"] is None:
        raise HTTPException(503, f"model not loaded: {STATE['error']}")
    return STATE["model"]


def _log_prediction(record: dict, window: pd.DataFrame) -> None:
    """Structured JSONL logs: one line per prediction + the input rows (for the Evidently report)."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "predictions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        rows = window.reset_index(names="ts") if isinstance(window.index, pd.DatetimeIndex) else window
        with open(LOG_DIR / "inputs.jsonl", "a", encoding="utf-8") as f:
            for r in rows.to_dict(orient="records"):
                f.write(json.dumps({"request_id": record["request_id"], **r}, default=str) + "\n")
    except OSError as e:  # logging must never break serving
        log.warning("could not write prediction log: %s", e)


def _forecast(window: pd.DataFrame, mode: str) -> PredictResponse:
    model = _model()
    t0 = time.perf_counter()
    try:
        out = model.predict(window.reset_index(drop=True))
    except ValueError as e:
        PREDICTION_FAILURES.labels(mode, "invalid_input").inc()
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        PREDICTION_FAILURES.labels(mode, "model_error").inc()
        log.exception("inference failed")
        raise HTTPException(500, "inference failed") from e
    INFERENCE_SECONDS.observe(time.perf_counter() - t0)

    aqi = np.round(out["aqi_forecast"].to_numpy(float), 1)
    cats = aqi_category(aqi).astype(int)
    issued = window.index[-1] if isinstance(window.index, pd.DatetimeIndex) else None
    points = [ForecastPoint(horizon_h=int(h), aqi=float(a), category=int(c), category_label=CATEGORY_LABELS[c],
                            timestamp=issued + pd.Timedelta(hours=int(h)) if issued is not None else None)
              for h, a, c in zip(out["horizon_h"], aqi, cats)]

    drift = score_window(STATE["reference"], window) if STATE["reference"] else {}
    drifted = any(v > PSI_THRESHOLD for v in drift.values())
    STATE["drift"] = {"psi": drift, "drift_detected": drifted, "at": datetime.now(UTC).isoformat()}
    for ch, v in drift.items():
        DRIFT_PSI.labels(ch).set(v)
    DRIFT_DETECTED.set(int(drifted))
    PREDICTIONS.labels(mode).inc()
    for a in aqi:
        PREDICTED_AQI.observe(a)
    by_h = dict(zip(out["horizon_h"].astype(int), aqi))
    for h in (1, 24, 48):
        if h in by_h:
            FORECAST_H.labels(str(h)).set(by_h[h])

    resp = PredictResponse(
        model_source=model.source, model_version=model.version, issued_at=issued,
        aqi_24h=float(by_h.get(24, aqi[-1])), aqi_48h=float(by_h.get(48, aqi[-1])),
        forecast=points, drift_psi=drift, drift_detected=drifted)
    _log_prediction({"request_id": f"{time.time_ns():x}", "ts": datetime.now(UTC), "mode": mode,
                     "model_version": model.version, "aqi_24h": resp.aqi_24h, "aqi_48h": resp.aqi_48h,
                     "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "drift_detected": drifted,
                     "drift_psi": drift}, window)
    return resp


# ---------------------------------- routes ----------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    m = STATE["model"]
    body = {"status": "ok" if m else "unavailable", "model_loaded": m is not None,
            "model_source": m.source if m else None, "model_version": m.version if m else None,
            "context_length": CONTEXT_LENGTH, "uptime_s": round(time.time() - STATE["started"], 1)}
    if m is None:
        raise HTTPException(503, body)
    return body


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    window = pd.DataFrame([r.model_dump() for r in req.history[-CONTEXT_LENGTH:]])[CHANNELS]
    return _forecast(window, "manual")


@app.get("/predict/live", response_model=PredictResponse)
def predict_live():
    _model()
    try:
        window = live.latest_window(PARAMS, CONTEXT_LENGTH)
    except Exception as e:
        PREDICTION_FAILURES.labels("live", "upstream").inc()
        log.warning("live data fetch failed: %s", e)
        raise HTTPException(502, f"live data unavailable: {e}") from e
    resp = _forecast(window, "live")
    resp.data_source = window.attrs.get("source", "open-meteo")
    LIVE_SOURCE.labels(resp.data_source).inc()
    hist = window["aqi"].iloc[-48:]
    resp.history = [{"timestamp": t.isoformat(), "aqi": float(v)} for t, v in hist.items()]
    return resp


@app.get("/drift")
def drift():
    return {"threshold": PSI_THRESHOLD, "reference_loaded": STATE["reference"] is not None, **STATE["drift"]}
