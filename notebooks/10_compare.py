# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Compare the three models and test once
# MAGIC 1. Load the baseline rule, the Random Forest (08) and the LSTM (09) from MLflow.
# MAGIC 2. On the **validation** years only, choose each model's heat-flag line: the forecast value
# MAGIC    (88–96 °F) that best balances catching hot days and being right (highest F1).
# MAGIC 3. Pick the final model on validation MAE.
# MAGIC 4. Score all three on the **test** years (2022 onward) **once**, and log the results.
# MAGIC
# MAGIC Scoring comes from `metrics.py` in the repo, so this notebook must run from the
# MAGIC Databricks **Git folder** (`west-texas-weather-forecast/notebooks/10_compare`).

# COMMAND ----------

# PyTorch may not be preinstalled on serverless compute: install the CPU build if needed
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("torch") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch",
                           "--index-url", "https://download.pytorch.org/whl/cpu"])

# COMMAND ----------

import os

# Find the repo root (the folder holding metrics.py) and make it importable
here = os.getcwd()
while not os.path.exists(os.path.join(here, "metrics.py")) and os.path.dirname(here) != here:
    here = os.path.dirname(here)
if not os.path.exists(os.path.join(here, "metrics.py")):
    raise RuntimeError("metrics.py not found: open this notebook from the Git folder, not a copy")
sys.path.insert(0, here)

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

from metrics import improvement_pct, scores

FEATURES = "workspace.weather.features_daily"
user = spark.sql("SELECT current_user()").first()[0]
exp = mlflow.set_experiment(f"/Users/{user}/weather-forecast")

def latest_run(name):
    runs = mlflow.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = '{name}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if runs.empty:
        raise RuntimeError(f"no MLflow run named {name}: run its notebook first")
    return runs.iloc[0]["run_id"]

# COMMAND ----------

# Same columns the models were trained with (08 and 09)
RF_COLS = (["high_today", "low_today", "rain_today"]
           + [f"{p}_lag_{k}" for k in range(1, 8) for p in ("high", "low")]
           + ["high_avg_7d", "high_avg_30d", "rain_sum_7d", "rain_sum_30d",
              "season_sin", "season_cos", "lat", "lon"])
SEQ_HIGH = [f"high_lag_{k}" for k in range(7, 0, -1)] + ["high_today"]
SEQ_LOW = [f"low_lag_{k}" for k in range(7, 0, -1)] + ["low_today"]
TARGET = "target_high_tomorrow"

df = spark.table(FEATURES).toPandas()
df[["rain_today", "rain_sum_7d", "rain_sum_30d"]] = df[["rain_today", "rain_sum_7d", "rain_sum_30d"]].fillna(0.0)
parts = {name: df[df["split"] == name].reset_index(drop=True) for name in ("validation", "test")}

# COMMAND ----------

# The LSTM class must match 09_lstm exactly so the saved model can be loaded
class WeatherLSTM(nn.Module):
    def __init__(self, hidden=32, n_static=7):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], static], dim=1)).squeeze(1)

rf_run, lstm_run = latest_run("random_forest"), latest_run("lstm")
rf = mlflow.sklearn.load_model(f"runs:/{rf_run}/model")
lstm = mlflow.pytorch.load_model(f"runs:/{lstm_run}/model", map_location="cpu")
sc = mlflow.artifacts.load_dict(f"runs:/{lstm_run}/scaling.json")

def lstm_forecast(part):
    seq = (np.stack([part[SEQ_HIGH].values, part[SEQ_LOW].values], axis=-1) - sc["temp_mean"]) / sc["temp_std"]
    static = (part[sc["static_features"]].values - np.array(sc["static_mean"])) / np.array(sc["static_std"])
    lstm.eval()
    with torch.no_grad():
        delta = lstm(torch.tensor(seq, dtype=torch.float32), torch.tensor(static, dtype=torch.float32)).numpy()
    return part["high_today"].values + delta * sc["delta_std"] + sc["delta_mean"]

FORECASTS = {
    "baseline": lambda part: part["high_today"].values,
    "random_forest": lambda part: rf.predict(part[RF_COLS].astype(float)),
    "lstm": lstm_forecast,
}
fc = {split: {m: f(part) for m, f in FORECASTS.items()} for split, part in parts.items()}
actual = {split: part[TARGET].values for split, part in parts.items()}

# COMMAND ----------

# Step 2: choose each model's heat-flag line on VALIDATION only (highest F1)
def f1(s):
    r, p = s["heat_recall"] or 0, s["heat_precision"] or 0
    return 2 * r * p / (r + p) if r + p else 0

lines = np.arange(88.0, 96.01, 0.5)
flag_line = {}
for m in FORECASTS:
    best = max(lines, key=lambda x: f1(scores(actual["validation"], fc["validation"][m], flag_f=x)))
    flag_line[m] = float(best)
print("heat-flag line chosen on validation:", flag_line)

# COMMAND ----------

# Step 3: validation table and the final pick (lowest validation MAE)
def table(split):
    rows = []
    for m in FORECASTS:
        s = scores(actual[split], fc[split][m], flag_f=flag_line[m])
        rows.append({"model": m, "flag_line_f": flag_line[m], **s})
    t = pd.DataFrame(rows)
    t["better_than_baseline_pct"] = [improvement_pct(t.loc[0, "mae_f"], v) for v in t["mae_f"]]
    return t

val_table = table("validation")
final = val_table.loc[val_table["model"] != "baseline"].sort_values("mae_f").iloc[0]["model"]
print(f"final model (lowest validation MAE): {final}")
display(val_table)

# COMMAND ----------

# Step 4: the test years, scored ONCE
test_table = table("test")
display(test_table)

with mlflow.start_run(run_name="final_test"):
    mlflow.log_params({"final_model": final, "chosen_on": "validation 2019-2021",
                       "tested_on": "test 2022 onward", "random_forest_run": rf_run, "lstm_run": lstm_run,
                       **{f"flag_line_{m}": v for m, v in flag_line.items()}})
    for _, r in test_table.iterrows():
        mlflow.log_metrics({f"test_{r['model']}_{k}": r[k] for k in ("mae_f", "rmse_f", "heat_recall", "heat_precision")
                            if pd.notna(r[k])})
    mlflow.log_table(val_table, "validation_scores.json")
    mlflow.log_table(test_table, "test_scores.json")
print("Logged run 'final_test' to MLflow.")
