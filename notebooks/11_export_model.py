# Databricks notebook source
# MAGIC %md
# MAGIC # 11 · Export the final model for the API
# MAGIC The API runs outside Databricks, so it needs the model and a small slice of data as plain files:
# MAGIC
# MAGIC | File | What it holds |
# MAGIC |---|---|
# MAGIC | `lstm_state.pt` | The LSTM's trained weights (from the latest `lstm` run) |
# MAGIC | `scaling.json` | Scaling numbers, model size, heat-flag line (from `final_test`), run ids |
# MAGIC | `stations.json` | The 33 stations: name, location, miles from Lubbock, first and last day of data |
# MAGIC | `recent_weather.csv` | Each station's last 45 days of high, low and rain (enough for a forecast) |
# MAGIC | `test_forecasts.csv` | Every test-year forecast (2022 on), all stations: what the LSTM forecast vs the real high |
# MAGIC | `check_forecasts.csv` | Each station's newest forecast made here, so the laptop can confirm it gets the same |
# MAGIC
# MAGIC Model code comes from `forecast_model.py`, so run this from the Databricks **Git folder**.
# MAGIC Two checks run before anything is saved.

# COMMAND ----------

# PyTorch may not be preinstalled on serverless compute: install the CPU build if needed
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("torch") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch",
                           "--index-url", "https://download.pytorch.org/whl/cpu"])

# COMMAND ----------

import json
import os

# Find the repo root (the folder holding forecast_model.py) and make it importable
here = os.getcwd()
while not os.path.exists(os.path.join(here, "forecast_model.py")) and os.path.dirname(here) != here:
    here = os.path.dirname(here)
if not os.path.exists(os.path.join(here, "forecast_model.py")):
    raise RuntimeError("forecast_model.py not found: open this notebook from the Git folder, not a copy")
sys.path.insert(0, here)

import mlflow
import numpy as np
import pandas as pd
import torch
from pyspark.sql import Window
from pyspark.sql import functions as F

import __main__
import forecast_model as fm

# Always read the current forecast_model.py: a notebook that stayed attached
# would otherwise keep using the copy it imported on an earlier run
fm = importlib.reload(fm)

GOLD = "workspace.weather.gold_daily_weather"
FEATURES = "workspace.weather.features_daily"
OUT = "/Volumes/workspace/weather/exports"
RECENT_DAYS = 45

spark.sql("CREATE VOLUME IF NOT EXISTS workspace.weather.exports")
user = spark.sql("SELECT current_user()").first()[0]
exp = mlflow.set_experiment(f"/Users/{user}/weather-forecast")

def latest_run(name):
    runs = mlflow.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = '{name}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if runs.empty:
        raise RuntimeError(f"no MLflow run named {name}: run its notebook first")
    return runs.iloc[0]

# COMMAND ----------

# Load the LSTM saved by 09_lstm. It was pickled with the class defined in that notebook,
# so the same class must be visible under __main__ to unpickle it.
__main__.WeatherLSTM = fm.WeatherLSTM
lstm_run, final_run = latest_run("lstm"), latest_run("final_test")
lstm_id = lstm_run["run_id"]
if final_run["params.lstm_run"] != lstm_id:
    raise RuntimeError("final_test was scored with an older LSTM run: rerun 10_compare first")

saved = mlflow.pytorch.load_model(f"runs:/{lstm_id}/model", map_location="cpu")
sc = mlflow.artifacts.load_dict(f"runs:/{lstm_id}/scaling.json")
hidden = int(lstm_run["params.hidden"])

# Copy the weights into a fresh model from forecast_model.py (what the API will use)
model = fm.WeatherLSTM(hidden=hidden)
model.load_state_dict(saved.state_dict())
if sc["static_features"] != fm.STATIC:
    raise RuntimeError("static features in the run differ from forecast_model.STATIC")
scaling = {**{k: sc[k] for k in ("temp_mean", "temp_std", "static_mean", "static_std", "delta_mean", "delta_std")},
           "static_features": fm.STATIC, "hidden": hidden,
           "flag_line_f": float(final_run["params.flag_line_lstm"]),
           "lstm_run": lstm_id, "final_test_run": final_run["run_id"]}
fc = fm.Forecaster(model, scaling)
print(f"LSTM run {lstm_id}, hidden {hidden}, heat-flag line {fc.flag_line} °F")

# COMMAND ----------

# Check 1: the exported model forecasts exactly like the MLflow model on all test rows
test = spark.table(FEATURES).filter("split = 'test'").toPandas()
old = fm.Forecaster(saved, scaling).predict(test)
new = fc.predict(test)
diff1 = float(np.abs(old - new).max())
mae = float(np.abs(new - test["target_high_tomorrow"].values).mean())
print(f"test rows {len(test):,}: largest difference {diff1:.6f} °F, test MAE {mae:.2f} °F (10_compare said 5.87)")
assert diff1 < 1e-4, "exported model does not match the MLflow model"

# COMMAND ----------

# Check 2: features rebuilt from gold (the way the API will) match features_daily.
# Sample: each station's last 20 test days.
gold = spark.table(GOLD).select("station_id", "date", "high_f", "low_f", "rain_in", "lat", "lon").toPandas()
gold["date"] = pd.to_datetime(gold["date"])
sample = test.sort_values("date").groupby("station_id").tail(20)
compare_cols = fm.SEQ_HIGH + fm.SEQ_LOW + fm.STATIC + ["high_avg_7d"]
bad = []
by_station = {sid: g for sid, g in gold.groupby("station_id")}
for r in sample.itertuples(index=False):
    rebuilt = fm.features_for_day(by_station[r.station_id], r.date, r.lat, r.lon)
    if rebuilt is None:
        bad.append((r.station_id, r.date, "missing"))
        continue
    for c in compare_cols:
        a, b = rebuilt[c], getattr(r, c)
        if not ((pd.isna(a) and pd.isna(b)) or abs(a - b) < 1e-9):
            bad.append((r.station_id, r.date, c, a, b))
print(f"rows compared {len(sample):,}, columns each {len(compare_cols)}, mismatches {len(bad)}")
for b in bad[:10]:
    print(b)
assert not bad, "rebuilt features differ from features_daily"

# COMMAND ----------

# Export files
os.makedirs(OUT, exist_ok=True)
torch.save(model.state_dict(), f"{OUT}/lstm_state.pt")
with open(f"{OUT}/scaling.json", "w") as f:
    json.dump(scaling, f, indent=2)

# Stations
stations = (spark.table(GOLD)
            .groupBy("station_id", "station_name", "lat", "lon", "miles_from_lubbock")
            .agg(F.min("date").alias("first_date"), F.max("date").alias("last_date"))
            .orderBy("miles_from_lubbock").toPandas())
for c in ("first_date", "last_date"):
    stations[c] = stations[c].astype(str)
with open(f"{OUT}/stations.json", "w") as f:
    json.dump(stations.to_dict(orient="records"), f, indent=2)

# Each station's last 45 days of weather
w = Window.partitionBy("station_id")
recent = (spark.table(GOLD)
          .withColumn("station_last", F.max("date").over(w))
          .filter(F.col("date") > F.date_sub("station_last", RECENT_DAYS))
          .select("station_id", "date", "high_f", "low_f", "rain_in")
          .orderBy("station_id", "date").toPandas())
recent.to_csv(f"{OUT}/recent_weather.csv", index=False)

# Every test-year forecast: made on `date` for `forecast_for` (the next day) vs what really happened
test["forecast_high"] = np.round(new, 1)
history = test.assign(forecast_for=pd.to_datetime(test["date"]) + pd.Timedelta(days=1))
history = history.rename(columns={"target_high_tomorrow": "actual_high"}).sort_values(["forecast_for", "station_id"])
history[["forecast_for", "station_id", "forecast_high", "actual_high"]].to_csv(
    f"{OUT}/test_forecasts.csv", index=False, date_format="%Y-%m-%d")
old_file = f"{OUT}/forecast_history.csv"   # replaced by test_forecasts.csv
if os.path.exists(old_file):
    os.remove(old_file)

# Newest forecast per station from recent_weather (what the API should give)
recent["date"] = pd.to_datetime(recent["date"])
info = stations.set_index("station_id")
checks = []
for sid, g in recent.groupby("station_id"):
    for day in sorted(g["date"], reverse=True):
        row = fm.features_for_day(g, day, info.at[sid, "lat"], info.at[sid, "lon"])
        if row:
            checks.append({"station_id": sid, "date": str(row["date"]), "forecast_high": float(fc.predict([row])[0])})
            break
pd.DataFrame(checks).to_csv(f"{OUT}/check_forecasts.csv", index=False)

print(f"stations {len(stations)}, recent rows {len(recent):,}, history rows {len(history):,}, "
      f"stations with a newest forecast {len(checks)}")
display(pd.DataFrame(checks).sort_values("date"))
for name in sorted(os.listdir(OUT)):
    print(f"{name:24} {os.path.getsize(f'{OUT}/{name}') / 1024:8.1f} KB")
