import pandas as pd
import pytest

from clean import tenths_c_to_f, tenths_mm_to_inches, to_daily


def test_tenths_c_to_f():
    assert tenths_c_to_f(0) == 32          # 0.0 C = freezing
    assert tenths_c_to_f(1000) == 212      # 100.0 C = boiling
    assert tenths_c_to_f(328) == pytest.approx(91.04)


def test_tenths_mm_to_inches():
    assert tenths_mm_to_inches(254) == pytest.approx(1.0)


def test_to_daily_makes_one_row_per_day_and_drops_bad_values():
    raw = pd.DataFrame({
        "DATE": [20250101, 20250101, 20250101, 20250101, 20250102, 20250102, 20250102],
        "ELEMENT": ["TMAX", "TMIN", "PRCP", "SNOW", "TMAX", "TMIN", "PRCP"],
        "DATA_VALUE": [200, 0, 254, 5, 999, 50, 0],
        "Q_FLAG": [None, None, None, None, "X", None, None],  # 999 failed a quality check
    })
    daily = to_daily(raw)

    assert len(daily) == 2
    assert list(daily.columns) == ["date", "high_f", "low_f", "rain_in"]
    first = daily.iloc[0]
    assert first["high_f"] == 68.0 and first["low_f"] == 32.0 and first["rain_in"] == 1.0
    assert pd.isna(daily.iloc[1]["high_f"])  # bad value removed, not kept
