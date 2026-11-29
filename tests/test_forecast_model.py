import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import forecast_model as fm

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def daily(n=30, end="2026-07-15", high=90.0, low=65.0, rain=0.1):
    dates = pd.date_range(end=end, periods=n)
    return pd.DataFrame({"date": dates, "high_f": high + np.arange(n), "low_f": low, "rain_in": rain})


def test_spark_round_half_away_from_zero():
    assert fm.spark_round(2.675, 2) == 2.68  # Python's round() gives 2.67
    assert fm.spark_round(0.25, 1) == 0.3   # Python's round() gives 0.2
    assert fm.spark_round(-0.25, 1) == -0.3
    assert math.isnan(fm.spark_round(float("nan"), 1))


def test_lags_are_calendar_days_oldest_first():
    d = daily()
    row = fm.features_for_day(d, "2026-07-15", 33.6, -101.8)
    assert row["high_today"] == 119.0          # last of 90..119
    assert row["high_lag_1"] == 118.0
    assert row["high_lag_7"] == 112.0
    assert [row[c] for c in fm.SEQ_HIGH] == [112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0, 119.0]


def test_averages_and_sums_match_spark_rules():
    row = fm.features_for_day(daily(), "2026-07-15", 33.6, -101.8)
    assert row["high_avg_7d"] == 116.0         # mean of 113..119
    assert row["high_avg_30d"] == 104.5        # mean of 90..119
    assert row["rain_sum_7d"] == 0.7
    assert row["rain_sum_30d"] == 3.0


def test_missing_day_in_window_gives_no_row():
    d = daily()
    d.loc[d["date"] == "2026-07-10", "low_f"] = np.nan
    assert fm.features_for_day(d, "2026-07-15", 33.6, -101.8) is None


def test_gap_older_than_7_days_is_fine_and_skipped_in_averages():
    d = daily()
    d = d[d["date"] != "2026-07-01"]           # 14 days back: outside the 8-day sequence
    row = fm.features_for_day(d, "2026-07-15", 33.6, -101.8)
    assert row is not None
    assert row["rain_sum_30d"] == 2.9          # 29 days of rain


def test_all_rain_missing_is_nan_then_zero_in_predict():
    d = daily(rain=np.nan)
    row = fm.features_for_day(d, "2026-07-15", 33.6, -101.8)
    assert math.isnan(row["rain_sum_7d"])
    scaling = {"temp_mean": 70.0, "temp_std": 15.0, "static_mean": [0.0] * 7, "static_std": [1.0] * 7,
               "delta_mean": 0.0, "delta_std": 5.0, "hidden": 8, "flag_line_f": 93.0}
    torch.manual_seed(0)
    out = fm.Forecaster(fm.WeatherLSTM(hidden=8), scaling).predict([row, row])
    assert out.shape == (2,) and np.isfinite(out).all()


def test_season_wraps_around_new_year():
    dec31 = fm.features_for_day(daily(end="2025-12-31"), "2025-12-31", 33.6, -101.8)
    jan1 = fm.features_for_day(daily(end="2026-01-01"), "2026-01-01", 33.6, -101.8)
    assert abs(dec31["season_cos"] - jan1["season_cos"]) < 0.01


@pytest.mark.skipif(not (ARTIFACTS / "lstm_state.pt").exists(), reason="model not exported yet")
def test_exported_model_gives_the_same_forecasts_as_databricks():
    fc = fm.Forecaster.load(ARTIFACTS)
    stations = pd.read_json(ARTIFACTS / "stations.json").set_index("station_id")
    recent = pd.read_csv(ARTIFACTS / "recent_weather.csv", parse_dates=["date"])
    checks = pd.read_csv(ARTIFACTS / "check_forecasts.csv")
    assert len(checks) > 0
    for c in checks.itertuples(index=False):
        g = recent[recent["station_id"] == c.station_id]
        row = fm.features_for_day(g, c.date, stations.at[c.station_id, "lat"], stations.at[c.station_id, "lon"])
        assert row is not None, c.station_id
        assert abs(fc.predict([row])[0] - c.forecast_high) < 0.01, c.station_id


def test_sum_is_one_by_one_in_order_like_spark():
    values = [0.1] * 10
    assert fm.spark_sum(values) != 1.0          # one-by-one float adding drifts
    assert fm.spark_sum(values) == 0.9999999999999999
    assert math.isnan(fm.spark_sum([np.nan, np.nan]))
    assert fm.spark_avg([1.0, np.nan, 2.0]) == 1.5
