# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Random Forest
# MAGIC A scikit-learn Random Forest: many decision trees, each voting on tomorrow's high.
# MAGIC It uses every feature: the last 7 days of highs and lows, 7- and 30-day averages, rain,
# MAGIC season and station location.
# MAGIC
# MAGIC Trained on **1990–2018**, scored on **2019–2021** (validation), same measures as the
# MAGIC baseline (07). Test years stay untouched. The run, settings and model are logged in MLflow.

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor

FEATURES = "workspace.weather.features_daily"
HEAT_F = 95.0
BASELINE_VAL_MAE = 7.23  # from 07_baseline
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/weather-forecast")

FEATURE_COLS = (["high_today", "low_today", "rain_today"]
                + [f"{p}_lag_{k}" for k in range(1, 8) for p in ("high", "low")]
                + ["high_avg_7d", "high_avg_30d", "rain_sum_7d", "rain_sum_30d",
                   "season_sin", "season_cos", "lat", "lon"])
TARGET = "target_high_tomorrow"

table = spark.table(FEATURES).filter("split IN ('train', 'validation')")
df = table.select("split", "station_id", "date", *FEATURE_COLS, TARGET).toPandas()

# Rain is sometimes not recorded; treat missing rain as 0 (temperatures are always present here)
rain_cols = ["rain_today", "rain_sum_7d", "rain_sum_30d"]
df[rain_cols] = df[rain_cols].fillna(0.0)

train, val = df[df["split"] == "train"], df[df["split"] == "validation"]
X_train, y_train = train[FEATURE_COLS].astype(float), train[TARGET].astype(float)
X_val, y_val = val[FEATURE_COLS].astype(float), val[TARGET].astype(float)
print(f"train rows: {len(train):,}   validation rows: {len(val):,}   features: {len(FEATURE_COLS)}")

# COMMAND ----------

def scores(actual, forecast):
    """MAE, RMSE (°F) and heat-stress recall/precision (95 °F or more)."""
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    err = forecast - actual
    hot_real, hot_pred = actual >= HEAT_F, forecast >= HEAT_F
    hits = int((hot_real & hot_pred).sum())
    return {
        "mae_f": round(float(np.abs(err).mean()), 2),
        "rmse_f": round(float(np.sqrt((err ** 2).mean())), 2),
        "heat_recall": round(hits / hot_real.sum(), 3) if hot_real.sum() else None,
        "heat_precision": round(hits / hot_pred.sum(), 3) if hot_pred.sum() else None,
    }

# COMMAND ----------

PARAMS = {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 20,
          "max_features": 0.5, "n_jobs": -1, "random_state": 42}

with mlflow.start_run(run_name="random_forest") as run:
    model = RandomForestRegressor(**PARAMS).fit(X_train, y_train)
    s = scores(y_val, model.predict(X_val))

    mlflow.log_params({"model": "random forest", "scored_on": "validation 2019-2021",
                       "features": len(FEATURE_COLS), "train_rows": len(train), **PARAMS})
    mlflow.log_metrics({f"val_{k}": v for k, v in s.items() if v is not None})
    mlflow.sklearn.log_model(model, name="model",
                             signature=infer_signature(X_val.head(100), model.predict(X_val.head(100))),
                             input_example=X_val.head(3))

for k, v in s.items():
    print(f"{k:15} {v}")
better = (BASELINE_VAL_MAE - s["mae_f"]) / BASELINE_VAL_MAE * 100
print(f"\nBaseline MAE {BASELINE_VAL_MAE} °F -> Random Forest MAE {s['mae_f']} °F ({better:.1f}% better)")

# COMMAND ----------

# Which features the forest relied on most
importance = (pd.DataFrame({"feature": FEATURE_COLS, "importance": model.feature_importances_})
              .sort_values("importance", ascending=False).round(3))
display(importance.head(10))

# COMMAND ----------

# Error by month, next to the baseline's (same validation days)
val_out = val.assign(forecast=model.predict(X_val), month=pd.to_datetime(val["date"]).dt.month)
by_month = (val_out.groupby("month")
            .apply(lambda g: pd.Series({"rf_mae_f": (g["forecast"] - g[TARGET]).abs().mean(),
                                        "baseline_mae_f": (g["high_today"] - g[TARGET]).abs().mean()}))
            .round(2).reset_index())
display(by_month)
