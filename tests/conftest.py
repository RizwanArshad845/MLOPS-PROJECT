import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.models.patchtst_pyfunc import CHANNELS
from src.serving import api
from src.serving.model_loader import LoadedModel


def stub_predict(df: pd.DataFrame) -> pd.DataFrame:
    """Persistence-like stub: forecast = last observed AQI. Mirrors the real model's I/O contract."""
    x = df[CHANNELS].to_numpy(float)
    if np.isnan(x).any():
        raise ValueError("NaN in input")
    last = float(df["aqi"].iloc[-1])
    return pd.DataFrame({"horizon_h": np.arange(1, 49), "aqi_forecast": np.full(48, last)})


def make_row(**overrides) -> dict:
    row = {"aqi": 180.0, "temperature_2m": 20.0, "relative_humidity_2m": 60.0, "wind_speed_10m": 8.0,
           "surface_pressure": 985.0, "precipitation": 0.0, "wind_u": 0.0, "wind_v": 1.0}
    return {**row, **overrides}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "load_model", lambda: LoadedModel(stub_predict, "stub", "test", 168))
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)
    with TestClient(api.app) as c:
        yield c
