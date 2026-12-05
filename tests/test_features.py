import numpy as np
import pandas as pd
import pytest

from src.features.build_features import series_from_frames
from src.utils.common import aqi_category, load_params, pm25_to_aqi


@pytest.mark.parametrize("pm25, aqi", [(0.0, 0), (9.0, 50), (35.4, 100), (55.4, 150), (125.4, 200),
                                       (225.4, 300), (325.4, 500), (900.0, 500)])
def test_pm25_to_aqi_breakpoints(pm25, aqi):
    assert pm25_to_aqi([pm25])[0] == aqi


def test_aqi_category_edges():
    assert aqi_category([0, 50, 51, 100, 101, 150, 151, 200, 201, 300, 301]).tolist() == \
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]


def test_series_from_frames_builds_aqi_wind_vectors_and_fills_short_gaps():
    p = load_params()
    ts = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    aqi = pd.DataFrame({"timestamp": ts, "pm25": [10.0, np.nan, 30.0, 40.0, 50.0, 60.0]})
    weather = pd.DataFrame({"timestamp": ts, "temperature_2m": 20.0, "relative_humidity_2m": 50.0,
                            "wind_speed_10m": 5.0, "wind_direction_10m": [0, 90, 180, 270, 360, 45],
                            "surface_pressure": 990.0, "precipitation": 0.0})
    s = series_from_frames(aqi, weather, p)
    assert s.loc[ts[1], "pm25"] == pytest.approx(20.0)  # interpolated
    assert "wind_direction_10m" not in s
    np.testing.assert_allclose(s["wind_u"].iloc[:5], [0, 1, 0, -1, 0], atol=1e-9)
    np.testing.assert_allclose(s["wind_v"].iloc[:5], [1, 0, -1, 0, 1], atol=1e-9)
    assert s["aqi"].iloc[0] == pm25_to_aqi([10.0])[0]
