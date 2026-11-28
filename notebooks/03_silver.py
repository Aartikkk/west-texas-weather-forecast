# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Silver: clean daily high, low and rain
# MAGIC Reads `bronze_observations` and:
# MAGIC 1. keeps only **TMAX** (high), **TMIN** (low) and **PRCP** (rain),
# MAGIC 2. drops rows NOAA flagged as failing a quality check (`Q_FLAG` not empty),
# MAGIC 3. removes duplicates where both sources have the same station, day and element
# MAGIC    (Jan–Feb 2025 is in both the by_station and by_year files; the by_year row wins),
# MAGIC 4. turns text into a real date and numbers, and converts to °F and inches.
# MAGIC
# MAGIC Output is still "long": one row per station, day and element.

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

BRONZE = "workspace.weather.bronze_observations"
SILVER = "workspace.weather.silver_observations"
ELEMENTS = ["TMAX", "TMIN", "PRCP"]

# COMMAND ----------

bronze = spark.table(BRONZE)

kept = (bronze
        .filter(F.col("ELEMENT").isin(ELEMENTS))
        .filter(F.col("Q_FLAG").isNull() | (F.trim("Q_FLAG") == ""))
        .withColumn("from_by_year", F.col("source_file").rlike(r"^20[0-9]{2}\.csv$")))

# One row per station + day + element; prefer the by_year file (newer copy)
w = Window.partitionBy("ID", "DATE", "ELEMENT").orderBy(F.col("from_by_year").desc())
deduped = (kept.withColumn("rn", F.row_number().over(w))
           .filter("rn = 1").drop("rn"))

value = F.col("DATA_VALUE").cast("double")
silver = (deduped.select(
    F.col("ID").alias("station_id"),
    F.to_date("DATE", "yyyyMMdd").alias("date"),
    F.col("ELEMENT").alias("element"),
    # NOAA stores temps in tenths of °C and rain in tenths of mm
    F.when(F.col("ELEMENT") == "PRCP", F.round(value / 10 / 25.4, 2))
     .otherwise(F.round(value / 10 * 9 / 5 + 32, 1)).alias("value"),
    F.when(F.col("ELEMENT") == "PRCP", F.lit("in")).otherwise(F.lit("F")).alias("unit"),
    "source_file",
))

(silver.write.format("delta")
 .mode("overwrite")
 .option("overwriteSchema", True)
 .saveAsTable(SILVER))

# COMMAND ----------

# Check 1: how many rows each step removed
n_elements = bronze.filter(F.col("ELEMENT").isin(ELEMENTS)).count()
n_kept = kept.count()
n_silver = spark.table(SILVER).count()
print(f"high/low/rain rows in bronze : {n_elements:,}")
print(f"  dropped by quality flag    : {n_elements - n_kept:,}")
print(f"  dropped as duplicates      : {n_kept - n_silver:,}")
print(f"rows in {SILVER}: {n_silver:,}")

# COMMAND ----------

# Check 2: no duplicates left (should print 0)
table = spark.table(SILVER)
dupes = table.groupBy("station_id", "date", "element").count().filter("count > 1").count()
print(f"duplicate station/day/element rows: {dupes}")

# Check 3: value ranges look sensible (°F for temps, inches for rain)
display(table.groupBy("element", "unit")
        .agg(F.count("*").alias("rows"), F.min("value").alias("min"),
             F.round(F.avg("value"), 1).alias("avg"), F.max("value").alias("max"),
             F.min("date").alias("first_date"), F.max("date").alias("last_date"))
        .orderBy("element"))
