"""Load the PatchTST forecaster once at API startup.

MODEL_SOURCE=local    -> models/patchtst (DVC-pulled, baked into the image)          [default]
MODEL_SOURCE=registry -> MLflow registry models:/<model_name>/<stage> on DagsHub (needs MLFLOW_* env)
MODEL_SOURCE=auto     -> registry when MLFLOW_TRACKING_URI is set, falling back to local on any error
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.models.patchtst_pyfunc import PatchTSTForecaster
from src.utils.common import MODELS, get_logger, load_params

log = get_logger("model_loader")


@dataclass
class LoadedModel:
    predict: Callable[[pd.DataFrame], pd.DataFrame]  # window of CHANNELS -> horizon_h, aqi_forecast
    source: str
    version: str
    context_length: int


class _Context:
    """Stand-in for mlflow's PythonModelContext so the local path reuses PatchTSTForecaster as-is."""

    def __init__(self, artifacts: dict):
        self.artifacts = artifacts


def load_local(model_dir: Path | None = None) -> LoadedModel:
    model_dir = Path(model_dir or os.getenv("MODEL_DIR", MODELS / "patchtst"))
    f = PatchTSTForecaster()
    f.load_context(_Context({"model_dir": str(model_dir), "scaler": str(model_dir / "scaler.json")}))
    log.info("loaded PatchTST from %s", model_dir)
    return LoadedModel(lambda df: f.predict(None, df), "local", os.getenv("MODEL_VERSION", "dvc"),
                       f.context_length)


def load_registry() -> LoadedModel:
    import mlflow
    from mlflow.tracking import MlflowClient

    p = load_params()
    name, stage = p["registry"]["model_name"], p["registry"]["stage"]
    m = mlflow.pyfunc.load_model(f"models:/{name}/{stage}")
    try:
        version = MlflowClient().get_latest_versions(name, [stage])[0].version
    except Exception:  # version lookup is informational only
        version = "unknown"
    log.info("loaded %s v%s (%s) from MLflow registry", name, version, stage)
    return LoadedModel(m.predict, f"registry:{stage}", str(version), p["patchtst"]["context_length"])


def load_model() -> LoadedModel:
    mode = os.getenv("MODEL_SOURCE", "local").lower()
    if mode == "registry" or (mode == "auto" and os.getenv("MLFLOW_TRACKING_URI")):
        try:
            return load_registry()
        except Exception as e:
            if mode == "registry":
                raise
            log.warning("registry load failed (%s) - falling back to local model", e)
    return load_local()
