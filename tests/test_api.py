import pandas as pd

from src.serving import api
from tests.conftest import make_row


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["model_source"] == "stub"


def test_health_503_when_model_missing(monkeypatch):
    from fastapi.testclient import TestClient

    def boom():
        raise FileNotFoundError("no model")

    monkeypatch.setattr(api, "load_model", boom)
    monkeypatch.setitem(api.STATE, "model", None)
    with TestClient(api.app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"history": [make_row()] * 168}).status_code == 503


def test_predict_returns_48_hour_forecast(client, tmp_path):
    r = client.post("/predict", json={"history": [make_row(aqi=160.0)] * 168})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["forecast"]) == 48
    assert body["forecast"][0] == {"horizon_h": 1, "timestamp": None, "aqi": 160.0, "category": 3,
                                   "category_label": "Unhealthy"}
    assert body["aqi_24h"] == body["aqi_48h"] == 160.0
    assert set(body["drift_psi"]) == set(api.CHANNELS)
    assert (tmp_path / "predictions.jsonl").exists() and (tmp_path / "inputs.jsonl").exists()


def test_predict_uses_last_168_rows(client):
    rows = [make_row(aqi=10.0)] * 50 + [make_row(aqi=90.0)] * 168
    assert client.post("/predict", json={"history": rows}).json()["aqi_24h"] == 90.0


def test_predict_rejects_short_window(client):
    assert client.post("/predict", json={"history": [make_row()] * 100}).status_code == 422


def test_predict_rejects_out_of_range_values(client):
    rows = [make_row()] * 167 + [make_row(relative_humidity_2m=150.0)]
    assert client.post("/predict", json={"history": rows}).status_code == 422


def test_predict_rejects_missing_field(client):
    bad = make_row()
    del bad["wind_u"]
    assert client.post("/predict", json={"history": [make_row()] * 167 + [bad]}).status_code == 422


def test_live_endpoint_uses_live_window(client, monkeypatch):
    idx = pd.date_range("2026-12-01", periods=168, freq="h", tz="UTC")
    window = pd.DataFrame([make_row(aqi=250.0)] * 168, index=idx)[api.CHANNELS]
    monkeypatch.setattr(api.live, "latest_window", lambda p, n: window)
    body = client.get("/predict/live").json()
    assert body["aqi_48h"] == 250.0
    assert body["forecast"][0]["timestamp"].startswith("2026-12-08T00:00")
    assert len(body["history"]) == 48


def test_live_endpoint_reports_data_source(client, monkeypatch):
    idx = pd.date_range("2026-12-01", periods=168, freq="h", tz="UTC")
    window = pd.DataFrame([make_row()] * 168, index=idx)[api.CHANNELS]
    window.attrs["source"] = "hourly-snapshot"
    monkeypatch.setattr(api.live, "latest_window", lambda p, n: window)
    assert client.get("/predict/live").json()["data_source"] == "hourly-snapshot"


def test_live_endpoint_502_on_upstream_failure(client, monkeypatch):
    def fail(p, n):
        raise RuntimeError("timeout")

    monkeypatch.setattr(api.live, "latest_window", fail)
    assert client.get("/predict/live").status_code == 502


def test_metrics_exposes_custom_series(client):
    client.post("/predict", json={"history": [make_row()] * 168})
    text = client.get("/metrics").text
    for name in ("smogcast_predictions_total", "smogcast_prediction_aqi_bucket", "smogcast_input_drift_psi",
                 "smogcast_drift_detected", "http_request_duration_seconds"):
        assert name in text


def test_drift_endpoint(client):
    client.post("/predict", json={"history": [make_row()] * 168})
    body = client.get("/drift").json()
    assert body["reference_loaded"] and "psi" in body and isinstance(body["drift_detected"], bool)
