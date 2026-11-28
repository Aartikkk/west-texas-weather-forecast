# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Baseline: tomorrow's high = today's high
# MAGIC The simplest possible forecast. Every real model must beat it.
# MAGIC
# MAGIC Scored on the **validation** years (2019–2021) only. The test years (2022 onward) stay
# MAGIC untouched until the final comparison, so the final number is honest.
# MAGIC
# MAGIC Measures (all in °F):
# MAGIC - **MAE** – on average, how many degrees off the forecast is
# MAGIC - **RMSE** – like MAE but punishes big misses more
# MAGIC - **Heat-stress days** (high of 95 °F or more): **recall** = share of real hot days the forecast caught,
# MAGIC   **precision** = share of "hot" forecasts that were right
# MAGIC
# MAGIC The run is logged in MLflow (Experiments page, `weather-forecast`).

# COMMAND ----------

import mlflow
from pyspark.sql import functions as F

FEATURES = "workspace.weather.features_daily"
HEAT_F = 95.0
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/weather-forecast")

val = (spark.table(FEATURES)
       .filter(F.col("split") == "validation")
       .select("station_id", "station_name", "date",
               F.col("target_high_tomorrow").alias("actual"),
               F.col("high_today").alias("forecast")))

# COMMAND ----------

def scores(df):
    """MAE, RMSE and heat-stress precision/recall for a DataFrame with actual and forecast columns."""
    err = F.col("forecast") - F.col("actual")
    hot_real, hot_pred = F.col("actual") >= HEAT_F, F.col("forecast") >= HEAT_F
    r = df.agg(
        F.count("*").alias("rows"),
        F.avg(F.abs(err)).alias("mae"),
        F.sqrt(F.avg(err * err)).alias("rmse"),
        F.sum((hot_real & hot_pred).cast("int")).alias("hits"),
        F.sum(hot_real.cast("int")).alias("real_hot"),
        F.sum(hot_pred.cast("int")).alias("pred_hot"),
    ).first()
    return {
        "rows": r["rows"],
        "mae_f": round(r["mae"], 2),
        "rmse_f": round(r["rmse"], 2),
        "heat_recall": round(r["hits"] / r["real_hot"], 3) if r["real_hot"] else None,
        "heat_precision": round(r["hits"] / r["pred_hot"], 3) if r["pred_hot"] else None,
        "real_hot_days": r["real_hot"],
    }

s = scores(val)
for k, v in s.items():
    print(f"{k:15} {v}")

# COMMAND ----------

with mlflow.start_run(run_name="baseline_persistence"):
    mlflow.log_params({"model": "persistence (tomorrow = today)", "scored_on": "validation 2019-2021",
                       "heat_threshold_f": HEAT_F})
    mlflow.log_metrics({f"val_{k}": v for k, v in s.items() if v is not None and k != "rows"})
print("Logged to MLflow experiment 'weather-forecast'.")

# COMMAND ----------

# Error per station (validation years), closest stations first
display(val.groupBy("station_id", "station_name")
        .agg(F.count("*").alias("days"),
             F.round(F.avg(F.abs(F.col("forecast") - F.col("actual"))), 2).alias("mae_f"))
        .join(spark.table(FEATURES).select("station_id", "miles_from_lubbock").distinct(), "station_id")
        .orderBy("miles_from_lubbock"))

# COMMAND ----------

# Error by month: is the weather harder to guess in some seasons?
display(val.groupBy(F.month("date").alias("month"))
        .agg(F.round(F.avg(F.abs(F.col("forecast") - F.col("actual"))), 2).alias("mae_f"))
        .orderBy("month"))
