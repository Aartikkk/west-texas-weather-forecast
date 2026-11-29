"""The forecast model: the LSTM itself, the features it reads, and how to load and run it.

Used in two places, so both always agree:
- Databricks (notebooks/11_export_model.py) saves the trained model with it.
- The API loads the saved files with it and forecasts tomorrow's high.

Features are rebuilt from daily weather exactly like notebooks/06_features.py:
calendar-day look-backs, averages and sums that skip missing days, Spark-style rounding.
"""

import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

LAGS = 7
SEQ_HIGH = [f"high_lag_{k}" for k in range(LAGS, 0, -1)] + ["high_today"]  # oldest first
SEQ_LOW = [f"low_lag_{k}" for k in range(LAGS, 0, -1)] + ["low_today"]
STATIC = ["season_sin", "season_cos", "lat", "lon", "rain_sum_7d", "rain_sum_30d", "high_avg_30d"]
HISTORY_DAYS = 30  # the longest look-back (30-day average and rain sum)


class WeatherLSTM(nn.Module):
    """Reads 8 days of (high, low) in order plus 7 static numbers; predicts tomorrow's change (scaled)."""

    def __init__(self, hidden=32, n_static=7):  # 7 = len(STATIC)
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)  # h: last hidden state after reading all 8 days
        return self.head(torch.cat([h[-1], static], dim=1)).squeeze(1)


def spark_round(x, digits):
    """Round half away from zero on the printed value, like Spark's round().

    Python's round() uses banker's rounding and float error (2.675 -> 2.67); Spark gives 2.68.
    """
    if x is None or math.isnan(x):
        return float("nan")
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def spark_sum(values):
    """Add values one by one in date order, skipping missing ones, like Spark's window sum.

    The order matters: float error can push a value like 97.65 just above or below the half,
    which changes how it rounds. pandas and Python's sum() add in other ways, so they can differ.
    Returns NaN when every value is missing (Spark gives null).
    """
    total, count = 0.0, 0
    for v in values:
        if not pd.isna(v):
            total += float(v)
            count += 1
    return total if count else float("nan")


def spark_avg(values):
    """Average like Spark: the one-by-one sum divided by the number of non-missing values."""
    present = [v for v in values if not pd.isna(v)]
    return spark_sum(present) / len(present) if present else float("nan")


def features_for_day(daily, day, lat, lon):
    """Model inputs for one station on `day`, from its daily rows (columns date, high_f, low_f, rain_in).

    Returns a dict with the same column names as features_daily, or None when the day or any of
    the 7 days before it is missing a high or low (the same rows 06_features leaves out).
    """
    day = pd.Timestamp(day)
    by_date = daily.assign(date=pd.to_datetime(daily["date"])).set_index("date")
    window = by_date.reindex(pd.date_range(day - pd.Timedelta(days=HISTORY_DAYS - 1), day))

    row = {"date": day.date(), "lat": float(lat), "lon": float(lon)}
    for k in range(LAGS + 1):
        d = day - pd.Timedelta(days=k)
        high, low = window.at[d, "high_f"], window.at[d, "low_f"]
        if pd.isna(high) or pd.isna(low):
            return None
        name = "today" if k == 0 else f"lag_{k}"
        row[f"high_{name}"], row[f"low_{name}"] = float(high), float(low)

    last7 = window.iloc[-7:]
    row["high_avg_7d"] = spark_round(spark_avg(last7["high_f"]), 1)
    row["high_avg_30d"] = spark_round(spark_avg(window["high_f"]), 1)
    row["rain_sum_7d"] = spark_round(spark_sum(last7["rain_in"]), 2)
    row["rain_sum_30d"] = spark_round(spark_sum(window["rain_in"]), 2)
    doy = day.day_of_year
    row["season_sin"] = spark_round(math.sin(2 * math.pi * doy / 365.25), 4)
    row["season_cos"] = spark_round(math.cos(2 * math.pi * doy / 365.25), 4)
    return row


class Forecaster:
    """The trained LSTM plus its scaling numbers and heat-flag line."""

    def __init__(self, model, scaling):
        self.model = model.eval()
        self.s = scaling
        self.flag_line = scaling["flag_line_f"]

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        scaling = json.loads((folder / "scaling.json").read_text())
        model = WeatherLSTM(hidden=scaling["hidden"])
        model.load_state_dict(torch.load(folder / "lstm_state.pt", map_location="cpu", weights_only=True))
        return cls(model, scaling)

    def predict(self, rows):
        """Forecast high (°F) for tomorrow for each row of features (DataFrame or list of dicts)."""
        part = pd.DataFrame(rows)
        part[["rain_sum_7d", "rain_sum_30d"]] = part[["rain_sum_7d", "rain_sum_30d"]].fillna(0.0)
        s = self.s
        seq = np.stack([part[SEQ_HIGH].values, part[SEQ_LOW].values], axis=-1).astype(float)
        seq = (seq - s["temp_mean"]) / s["temp_std"]
        static = (part[STATIC].values.astype(float) - np.array(s["static_mean"])) / np.array(s["static_std"])
        with torch.no_grad():
            delta = self.model(torch.tensor(seq, dtype=torch.float32),
                               torch.tensor(static, dtype=torch.float32)).numpy()
        return part["high_today"].values + delta * s["delta_std"] + s["delta_mean"]

    def is_hot(self, forecast_high):
        """Heat-stress flag: the forecast is at or above the line chosen on validation years."""
        return bool(forecast_high >= self.flag_line)
