# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · PyTorch LSTM
# MAGIC A small neural network that reads the **last 8 days in order** (7 days ago … today),
# MAGIC each day as (high, low), the way you read a sentence word by word. It also gets the
# MAGIC season, rain totals, 30-day average and station location.
# MAGIC
# MAGIC It predicts the **change** from today's high (tomorrow minus today), which is easier to learn
# MAGIC than the raw temperature; the forecast is today's high plus that change.
# MAGIC
# MAGIC Trained on **1990–2018**. Validation years (**2019–2021**) pick when to stop training
# MAGIC (early stopping) and give the score. Test years stay untouched. Runs on CPU.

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

import mlflow
import numpy as np
import torch
from torch import nn

FEATURES = "workspace.weather.features_daily"
HEAT_F = 95.0
BASELINE_VAL_MAE = 7.23  # from 07_baseline
RF_VAL_MAE = 6.27        # from 08_random_forest
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/weather-forecast")
torch.manual_seed(42)
np.random.seed(42)

# Days in order, oldest first: 7 days ago ... yesterday, today
SEQ_HIGH = [f"high_lag_{k}" for k in range(7, 0, -1)] + ["high_today"]
SEQ_LOW = [f"low_lag_{k}" for k in range(7, 0, -1)] + ["low_today"]
STATIC = ["season_sin", "season_cos", "lat", "lon", "rain_sum_7d", "rain_sum_30d", "high_avg_30d"]
TARGET = "target_high_tomorrow"

df = (spark.table(FEATURES).filter("split IN ('train', 'validation')")
      .select("split", "date", *SEQ_HIGH, *SEQ_LOW, *STATIC, TARGET).toPandas())
df[["rain_sum_7d", "rain_sum_30d"]] = df[["rain_sum_7d", "rain_sum_30d"]].fillna(0.0)
train, val = df[df["split"] == "train"], df[df["split"] == "validation"]
print(f"train rows: {len(train):,}   validation rows: {len(val):,}")

# COMMAND ----------

# Scale inputs with TRAIN statistics only (validation must not leak into training)
temp_mean = float(np.concatenate([train[SEQ_HIGH].values, train[SEQ_LOW].values]).mean())
temp_std = float(np.concatenate([train[SEQ_HIGH].values, train[SEQ_LOW].values]).std())
static_mean = train[STATIC].mean().values
static_std = train[STATIC].std().values
delta_train = (train[TARGET] - train["high_today"]).values
delta_mean, delta_std = float(delta_train.mean()), float(delta_train.std())

def to_tensors(part):
    seq = np.stack([part[SEQ_HIGH].values, part[SEQ_LOW].values], axis=-1)   # (rows, 8 days, 2)
    seq = (seq - temp_mean) / temp_std
    static = (part[STATIC].values - static_mean) / static_std
    delta = ((part[TARGET] - part["high_today"]).values - delta_mean) / delta_std
    as_t = lambda a: torch.tensor(a, dtype=torch.float32)
    return as_t(seq), as_t(static), as_t(delta)

seq_tr, st_tr, y_tr = to_tensors(train)
seq_va, st_va, _ = to_tensors(val)
val_today = val["high_today"].values
val_actual = val[TARGET].values

# COMMAND ----------

class WeatherLSTM(nn.Module):
    def __init__(self, hidden=32, n_static=7):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)            # h: last hidden state after reading all 8 days
        return self.head(torch.cat([h[-1], static], dim=1)).squeeze(1)

def forecast(model, seq, static, today):
    """Forecast high in °F = today's high + predicted change."""
    model.eval()
    with torch.no_grad():
        delta = model(seq, static).numpy() * delta_std + delta_mean
    return today + delta

def scores(actual, fc):
    err = fc - actual
    hot_real, hot_pred = actual >= HEAT_F, fc >= HEAT_F
    hits = int((hot_real & hot_pred).sum())
    return {"mae_f": round(float(np.abs(err).mean()), 2),
            "rmse_f": round(float(np.sqrt((err ** 2).mean())), 2),
            "heat_recall": round(hits / hot_real.sum(), 3),
            "heat_precision": round(hits / hot_pred.sum(), 3) if hot_pred.sum() else None}

# COMMAND ----------

PARAMS = {"hidden": 32, "lr": 0.001, "batch_size": 512, "max_epochs": 20, "patience": 3}

model = WeatherLSTM(hidden=PARAMS["hidden"])
opt = torch.optim.Adam(model.parameters(), lr=PARAMS["lr"])
loss_fn = nn.L1Loss()  # trains directly on absolute error, matching MAE

with mlflow.start_run(run_name="lstm") as run:
    mlflow.log_params({"model": "pytorch lstm", "scored_on": "validation 2019-2021",
                       "sequence_days": 8, "static_features": len(STATIC), **PARAMS})
    best_mae, best_state, bad_epochs = float("inf"), None, 0
    n = len(y_tr)
    for epoch in range(1, PARAMS["max_epochs"] + 1):
        model.train()
        order = torch.randperm(n)
        for i in range(0, n, PARAMS["batch_size"]):
            idx = order[i:i + PARAMS["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(seq_tr[idx], st_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        val_mae = float(np.abs(forecast(model, seq_va, st_va, val_today) - val_actual).mean())
        mlflow.log_metric("val_mae_by_epoch", val_mae, step=epoch)
        print(f"epoch {epoch:2}  validation MAE {val_mae:.2f} °F")
        if val_mae < best_mae - 0.005:
            best_mae, best_state, bad_epochs = val_mae, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= PARAMS["patience"]:
                print("stopped early: validation stopped improving")
                break

    model.load_state_dict(best_state)
    s = scores(val_actual, forecast(model, seq_va, st_va, val_today))
    mlflow.log_metrics({f"val_{k}": v for k, v in s.items() if v is not None})
    mlflow.log_dict({"temp_mean": temp_mean, "temp_std": temp_std,
                     "static_mean": static_mean.tolist(), "static_std": static_std.tolist(),
                     "delta_mean": delta_mean, "delta_std": delta_std,
                     "static_features": STATIC}, "scaling.json")
    mlflow.pytorch.log_model(model, name="model")

print()
for k, v in s.items():
    print(f"{k:15} {v}")
print(f"\nBaseline {BASELINE_VAL_MAE} °F | Random Forest {RF_VAL_MAE} °F | LSTM {s['mae_f']} °F "
      f"({(BASELINE_VAL_MAE - s['mae_f']) / BASELINE_VAL_MAE * 100:.1f}% better than baseline)")
print(json.dumps({"best_validation_mae": round(best_mae, 2)}))
