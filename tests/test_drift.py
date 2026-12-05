import numpy as np
import pandas as pd

from src.monitoring.drift import PSI_THRESHOLD, build_reference, psi


def _series(n=5000, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"aqi": rng.normal(150 + shift, 40, n)}, index=idx)


def test_reference_bins_cover_training_data():
    ref = build_reference(_series(), pd.Timestamp("2030-01-01", tz="UTC"), channels=["aqi"])["all"]["aqi"]
    assert len(ref["probs"]) == len(ref["edges"]) + 1
    assert abs(sum(ref["probs"]) - 1) < 1e-3


def test_psi_near_zero_for_same_distribution():
    ref = build_reference(_series(), pd.Timestamp("2030-01-01", tz="UTC"), channels=["aqi"])["all"]["aqi"]
    assert psi(ref, _series(seed=1)["aqi"]) < 0.05


def test_psi_flags_shifted_distribution():
    ref = build_reference(_series(), pd.Timestamp("2030-01-01", tz="UTC"), channels=["aqi"])["all"]["aqi"]
    assert psi(ref, _series(shift=80, seed=1)["aqi"]) > PSI_THRESHOLD


def test_psi_ignores_nans_and_handles_empty():
    ref = build_reference(_series(), pd.Timestamp("2030-01-01", tz="UTC"), channels=["aqi"])["all"]["aqi"]
    assert np.isnan(psi(ref, [np.nan, np.nan]))


def test_month_matched_reference_selected_for_timestamped_windows():
    from src.monitoring.drift import reference_for, score_window

    s = _series(n=24 * 365)
    s.loc[s.index.month == 12, "aqi"] += 200  # strong seasonal pattern
    ref = build_reference(s, pd.Timestamp("2030-01-01", tz="UTC"), channels=["aqi"])
    dec = s[s.index.month == 12].iloc[:168]
    assert reference_for(ref, dec) is ref["by_month"]["12"]
    assert score_window(ref, dec)["aqi"] < PSI_THRESHOLD  # normal for December
    assert score_window(ref, dec.reset_index(drop=True))["aqi"] > PSI_THRESHOLD  # vs whole year


def test_roll_params_rewrites_only_dates():
    from src.monitoring.roll_params import apply, rolled_dates

    text = 'data:\n  start_date: "2023-01-01"\n  end_date: "2024-12-31"\nsplit:\n' \
           '  train_end: "2024-06-30 23:00"\n  val_end: "2024-09-30 23:00"   # comment kept\n'
    out = apply(text, rolled_dates(pd.Timestamp("2026-11-29")))
    assert 'end_date: "2026-11-29"' in out and 'start_date: "2023-01-01"' in out
    assert 'val_end: "2026-08-29 23:00"   # comment kept' in out and 'train_end: "2026-05-29 23:00"' in out
