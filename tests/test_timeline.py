import pandas as pd

import timeline as tl


def make(rows, heat_line=93.0, tmp_path=None):
    df = pd.DataFrame(rows, columns=["forecast_for", "station_id", "forecast_high", "actual_high"])
    p = tmp_path / "t.csv"
    df.to_csv(p, index=False)
    return tl.load(p, heat_line)


def test_outcomes_of_the_heat_flag():
    assert tl.outcome(True, True) == "caught"
    assert tl.outcome(True, False) == "missed"
    assert tl.outcome(False, True) == "false_alarm"
    assert tl.outcome(False, False) == "none"


def test_load_adds_miss_and_outcome(tmp_path):
    df = make([("2025-07-01", "A", 96.0, 97.0), ("2025-07-01", "B", 94.0, 90.0)], tmp_path=tmp_path)
    a, b = df.iloc[0], df.iloc[1]
    assert a["miss_f"] == -1.0 and a["outcome"] == "caught"
    assert b["miss_f"] == 4.0 and b["outcome"] == "false_alarm"


def test_daily_summary_counts(tmp_path):
    df = make([("2025-07-01", "A", 96.0, 97.0), ("2025-07-01", "B", 90.0, 96.0), ("2025-07-02", "A", 80.0, 82.0)],
              tmp_path=tmp_path)
    days = tl.daily_summary(df).set_index("date")
    assert days.at["2025-07-01", "reporting"] == 2
    assert days.at["2025-07-01", "heat_days"] == 2
    assert days.at["2025-07-01", "caught"] == 1
    assert days.at["2025-07-01", "mean_abs_miss_f"] == 3.5


def test_longest_heat_wave_needs_back_to_back_days():
    days = pd.DataFrame({"date": ["2025-07-01", "2025-07-02", "2025-07-03", "2025-07-05", "2025-07-06"],
                         "reporting": [30] * 5, "heat_days": [20, 20, 20, 30, 30]})
    wave = tl.longest_heat_wave(days)
    assert wave == {"start": "2025-07-01", "end": "2025-07-03", "length": 3}


def test_compact_uses_day_numbers(tmp_path):
    df = make([("2025-07-01", "A", 96.0, 97.0), ("2025-07-03", "A", 90.0, 91.5)], tmp_path=tmp_path)
    c = tl.compact(df)
    assert c["start"] == "2025-07-01"
    assert c["stations"]["A"] == [[0, 96.0, 97.0], [2, 90.0, 91.5]]
