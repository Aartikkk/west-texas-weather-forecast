import pytest

from metrics import improvement_pct, scores


def test_perfect_forecast():
    s = scores([90, 96, 100], [90, 96, 100])
    assert s["mae_f"] == 0 and s["rmse_f"] == 0
    assert s["heat_recall"] == 1.0 and s["heat_precision"] == 1.0


def test_mae_and_rmse():
    # errors: +2, -2, +4  -> MAE 8/3, RMSE sqrt(24/3)
    s = scores([70, 80, 60], [72, 78, 64])
    assert s["mae_f"] == pytest.approx(2.67)
    assert s["rmse_f"] == pytest.approx(2.83)


def test_heat_recall_and_precision():
    actual = [96, 97, 90, 80]     # 2 real hot days
    forecast = [95, 92, 96, 80]   # flags day 1 (right) and day 3 (wrong), misses day 2
    s = scores(actual, forecast)
    assert s["heat_recall"] == 0.5
    assert s["heat_precision"] == 0.5


def test_lower_flag_line_catches_more_hot_days():
    actual, forecast = [96, 97], [95, 93]
    assert scores(actual, forecast)["heat_recall"] == 0.5
    assert scores(actual, forecast, flag_f=93)["heat_recall"] == 1.0


def test_no_hot_days_gives_none_not_an_error():
    s = scores([60, 70], [61, 69])
    assert s["heat_recall"] is None and s["heat_precision"] is None


def test_bad_input():
    with pytest.raises(ValueError):
        scores([1, 2], [1])
    with pytest.raises(ValueError):
        scores([], [])


def test_improvement_pct():
    assert improvement_pct(7.23, 6.27) == 13.3
