# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Quality checks on the Gold table
# MAGIC Tests on the **data** (pytest in the repo tests the **code**).
# MAGIC Each check prints PASS or FAIL; the last cell stops with an error if any check failed,
# MAGIC so a scheduled job would show a red failure instead of training on bad data.

# COMMAND ----------

from pyspark.sql import functions as F

GOLD = "workspace.weather.gold_daily_weather"
TEMP_MIN_F, TEMP_MAX_F, RAIN_MAX_IN = -30.0, 125.0, 15.0  # same as quality.py
EXPECTED_STATIONS = 33

table = spark.table(GOLD)

# Each check = (name, number of bad rows); 0 bad rows = PASS
checks = [
    ("one row per station per day",
     table.groupBy("station_id", "date").count().filter("count > 1").count()),
    ("every row has a station name", table.filter(F.col("station_name").isNull()).count()),
    ("high within -30..125 F", table.filter(~F.col("high_f").between(TEMP_MIN_F, TEMP_MAX_F)).count()),
    ("low within -30..125 F", table.filter(~F.col("low_f").between(TEMP_MIN_F, TEMP_MAX_F)).count()),
    ("high not below low", table.filter(F.col("high_f") < F.col("low_f")).count()),
    ("rain within 0..15 in", table.filter(~F.col("rain_in").between(0, RAIN_MAX_IN)).count()),
    ("no empty days", table.filter(F.coalesce("high_f", "low_f", "rain_in").isNull()).count()),
    ("no future dates", table.filter(F.col("date") > F.current_date()).count()),
    (f"{EXPECTED_STATIONS} stations",
     abs(table.select("station_id").distinct().count() - EXPECTED_STATIONS)),
]

for name, bad in checks:
    print(f"{'PASS' if bad == 0 else 'FAIL'}  {name}" + (f"  ({bad:,} bad rows)" if bad else ""))

# COMMAND ----------

failed = [name for name, bad in checks if bad]
assert not failed, f"Quality checks failed: {failed}"
print(f"All {len(checks)} checks passed on {table.count():,} rows.")
