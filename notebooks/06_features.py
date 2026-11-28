# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Features: the training table for the forecast model
# MAGIC One row per station per day (from 1990), with:
# MAGIC - **the past:** high and low for each of the last 7 days, 7- and 30-day averages of high and rain,
# MAGIC - **the season:** day of year as sine/cosine (so Dec 31 and Jan 1 are neighbours),
# MAGIC - **the answer to predict:** `target_high_tomorrow`.
# MAGIC
# MAGIC "Last 7 days" means the 7 calendar days before, not the 7 rows before, so a gap in a
# MAGIC station's record never mixes up days. Rows with any missing high/low in that window are left out.
# MAGIC
# MAGIC A `split` column divides rows **by time** (never randomly, so the model can't peek at the future):
# MAGIC train = 1990–2018, validation = 2019–2021, test = 2022 onward.

# COMMAND ----------

import math

from pyspark.sql import Window
from pyspark.sql import functions as F

GOLD = "workspace.weather.gold_daily_weather"
FEATURES = "workspace.weather.features_daily"
START = "1990-01-01"
LAGS = 7

# COMMAND ----------

# Start 30 days early so the first 1990 rows have a full history
gold = (spark.table(GOLD)
        .filter(F.col("date") >= F.date_sub(F.lit(START), 30))
        .withColumn("day_num", F.datediff("date", F.lit(START))))

def days(start, end):
    """Window over calendar days start..end relative to each row (e.g. -7..-7 = one week ago)."""
    return Window.partitionBy("station_id").orderBy("day_num").rangeBetween(start, end)

lag_cols = []
for k in range(1, LAGS + 1):
    lag_cols += [F.first("high_f").over(days(-k, -k)).alias(f"high_lag_{k}"),
                 F.first("low_f").over(days(-k, -k)).alias(f"low_lag_{k}")]

doy = F.dayofyear("date")
features = gold.select(
    "station_id", "station_name", "date", "lat", "lon", "miles_from_lubbock",
    F.col("high_f").alias("high_today"),
    F.col("low_f").alias("low_today"),
    F.col("rain_in").alias("rain_today"),
    *lag_cols,
    F.round(F.avg("high_f").over(days(-6, 0)), 1).alias("high_avg_7d"),
    F.round(F.avg("high_f").over(days(-29, 0)), 1).alias("high_avg_30d"),
    F.round(F.sum("rain_in").over(days(-6, 0)), 2).alias("rain_sum_7d"),
    F.round(F.sum("rain_in").over(days(-29, 0)), 2).alias("rain_sum_30d"),
    F.round(F.sin(2 * math.pi * doy / 365.25), 4).alias("season_sin"),
    F.round(F.cos(2 * math.pi * doy / 365.25), 4).alias("season_cos"),
    F.first("high_f").over(days(1, 1)).alias("target_high_tomorrow"),
)

required = ["high_today", "low_today", "target_high_tomorrow"] + [f"{p}_lag_{k}" for k in range(1, LAGS + 1) for p in ("high", "low")]
year = F.year("date")
features = (features
            .filter(F.col("date") >= F.lit(START))
            .dropna(subset=required)
            .withColumn("split", F.when(year <= 2018, "train").when(year <= 2021, "validation").otherwise("test")))

(features.write.format("delta")
 .mode("overwrite")
 .option("overwriteSchema", True)
 .saveAsTable(FEATURES))

# COMMAND ----------

# Check 1: rows per split (train should be the biggest, test the newest)
table = spark.table(FEATURES)
print(f"{FEATURES}: {table.count():,} rows, {table.select('station_id').distinct().count()} stations, {len(table.columns)} columns")
display(table.groupBy("split")
        .agg(F.count("*").alias("rows"), F.min("date").alias("first_date"), F.max("date").alias("last_date"))
        .orderBy("first_date"))

# COMMAND ----------

# Check 2: a lag really is the day before (should print 0 mismatches)
gold_highs = spark.table(GOLD).select("station_id", F.date_add("date", 1).alias("date"), F.col("high_f").alias("gold_high"))
mismatch = (table.join(gold_highs, ["station_id", "date"])
            .filter(F.col("high_lag_1") != F.col("gold_high")).count())
print(f"high_lag_1 not equal to yesterday's high: {mismatch}")

# COMMAND ----------

# Check 3: Lubbock airport, last 5 rows
display(table.filter(F.col("station_id") == "USW00023042").orderBy(F.col("date").desc())
        .select("date", "high_today", "high_lag_1", "high_lag_2", "high_avg_7d", "rain_sum_30d",
                "season_sin", "season_cos", "target_high_tomorrow", "split")
        .limit(5))
