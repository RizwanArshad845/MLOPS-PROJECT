"""Runs the real PatchTST model when its weights are present (after `dvc pull`); skipped in lint/test CI."""
import pandas as pd
import pytest

from src.models.patchtst_pyfunc import CHANNELS
from src.utils.common import MODELS, PROCESSED

pytestmark = pytest.mark.skipif(not (MODELS / "patchtst" / "model.safetensors").exists()
                                or not (PROCESSED / "series.parquet").exists(),
                                reason="model weights / data not pulled")


def test_real_model_forecasts_48_hours_in_range():
    pytest.importorskip("torch")
    from src.serving.model_loader import load_local

    m = load_local()
    window = pd.read_parquet(PROCESSED / "series.parquet")[CHANNELS].dropna().iloc[-m.context_length:]
    out = m.predict(window.reset_index(drop=True))
    assert len(out) == 48 and out["aqi_forecast"].between(0, 500).all()
