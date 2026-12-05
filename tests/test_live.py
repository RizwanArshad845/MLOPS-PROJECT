"""Live-window source selection: Open-Meteo first, hourly snapshot as a fresh-only fallback."""
import pandas as pd
import pytest

from src.models.patchtst_pyfunc import CHANNELS
from src.serving import live

NOW = pd.Timestamp("2026-12-05T12:00Z")


def _window(end: pd.Timestamp, n: int = 168) -> pd.DataFrame:
    idx = pd.date_range(end=end, periods=n, freq="h")
    return pd.DataFrame({c: 1.0 for c in CHANNELS}, index=idx)


class _Resp:
    def __init__(self, text: str, status: int = 200):
        self.text, self.status_code = text, status


@pytest.fixture(autouse=True)
def _no_cache():
    live._cache.clear()
    yield
    live._cache.clear()


def _snapshot_csv(end: pd.Timestamp) -> str:
    return _window(end).to_csv(index_label="timestamp", date_format="%Y-%m-%dT%H:%M:%SZ")


def test_open_meteo_is_used_first(monkeypatch):
    monkeypatch.setattr(live, "window_from_open_meteo", lambda p, n, now=None: _window(NOW))
    monkeypatch.setattr(live, "window_from_snapshot", lambda *a, **k: pytest.fail("snapshot should not be read"))
    assert live.latest_window({}, 168, NOW).attrs["source"] == "open-meteo"


def test_falls_back_to_fresh_snapshot_on_429(monkeypatch):
    def rate_limited(p, n, now=None):
        raise RuntimeError("Open-Meteo HTTP 429: Daily API request limit exceeded")

    monkeypatch.setattr(live, "window_from_open_meteo", rate_limited)
    monkeypatch.setattr(live.requests, "get", lambda *a, **k: _Resp(_snapshot_csv(NOW - pd.Timedelta(hours=1))))
    w = live.latest_window({}, 168, NOW)
    assert w.attrs["source"] == "hourly-snapshot"
    assert len(w) == 168 and list(w.columns) == CHANNELS


def test_stale_snapshot_is_rejected(monkeypatch):
    def down(p, n, now=None):
        raise RuntimeError("Open-Meteo HTTP 429")

    monkeypatch.setattr(live, "window_from_open_meteo", down)
    monkeypatch.setattr(live.requests, "get", lambda *a, **k: _Resp(_snapshot_csv(NOW - pd.Timedelta(days=2))))
    with pytest.raises(RuntimeError, match="stale"):
        live.latest_window({}, 168, NOW)
