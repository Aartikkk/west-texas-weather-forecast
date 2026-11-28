# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Gold: one row per station per day
# MAGIC Turns `silver_observations` (one row per reading) into a tidy daily table:
# MAGIC **station, date, high °F, low °F, rain in**, plus the station's name, location
# MAGIC and distance from Lubbock. Impossible values (see `quality.py`) are set to null.
# MAGIC A day stays in the table if at least one value exists; missing values are left
# MAGIC empty (null), not guessed.

# COMMAND ----------

from pyspark.sql import functions as F

VOLUME_PATH = "/Volumes/workspace/weather/raw"
SILVER = "workspace.weather.silver_observations"
GOLD = "workspace.weather.gold_daily_weather"

# COMMAND ----------

daily = (spark.table(SILVER)
         .groupBy("station_id", "date")
         .pivot("element", ["TMAX", "TMIN", "PRCP"])
         .agg(F.first("value"))
         .withColumnRenamed("TMAX", "high_f")
         .withColumnRenamed("TMIN", "low_f")
         .withColumnRenamed("PRCP", "rain_in"))

# COMMAND ----------

# Quality rules (same limits as quality.py in the repo): impossible values become null
TEMP_MIN_F, TEMP_MAX_F, RAIN_MAX_IN = -30.0, 125.0, 15.0

def temp_ok(c):
    return F.col(c).between(TEMP_MIN_F, TEMP_MAX_F)

bad_pair = F.col("high_f") < F.col("low_f")  # high below low: can't tell which is wrong, drop both
rules = {
    "high out of range": F.col("high_f").isNotNull() & ~temp_ok("high_f"),
    "low out of range": F.col("low_f").isNotNull() & ~temp_ok("low_f"),
    "high below low": bad_pair,
    "rain out of range": F.col("rain_in").isNotNull() & ~F.col("rain_in").between(0, RAIN_MAX_IN),
}
counts = daily.select([F.sum(cond.cast("int")).alias(name) for name, cond in rules.items()]).first()
for name in rules:
    print(f"{name}: {counts[name] or 0:,} days set to null")

daily = (daily
         .withColumn("high_f", F.when(temp_ok("high_f") & ~F.coalesce(bad_pair, F.lit(False)), F.col("high_f")))
         .withColumn("low_f", F.when(temp_ok("low_f") & ~F.coalesce(bad_pair, F.lit(False)), F.col("low_f")))
         .withColumn("rain_in", F.when(F.col("rain_in").between(0, RAIN_MAX_IN), F.col("rain_in")))
         .filter(F.coalesce("high_f", "low_f", "rain_in").isNotNull()))  # drop days left with nothing

stations = (spark.read.option("header", True).csv(f"{VOLUME_PATH}/stations.csv")
            .select(F.col("id").alias("station_id"),
                    F.col("name").alias("station_name"),
                    F.col("lat").cast("double").alias("lat"),
                    F.col("lon").cast("double").alias("lon"),
                    F.round(F.col("miles").cast("double"), 1).alias("miles_from_lubbock")))

gold = (daily.join(stations, "station_id", "left")
        .select("station_id", "station_name", "date", "high_f", "low_f", "rain_in",
                "lat", "lon", "miles_from_lubbock"))

(gold.write.format("delta")
 .mode("overwrite")
 .option("overwriteSchema", True)
 .saveAsTable(GOLD))

# COMMAND ----------

# Check 1: size, and one row per station per day (duplicates should be 0)
table = spark.table(GOLD)
dupes = table.groupBy("station_id", "date").count().filter("count > 1").count()
print(f"{GOLD}: {table.count():,} rows, {table.select('station_id').distinct().count()} stations")
print(f"duplicate station/day rows: {dupes}")
print(f"rows with no station name: {table.filter(F.col('station_name').isNull()).count()}")

# COMMAND ----------

# Check 2: Lubbock airport, last 10 days
display(table.filter(F.col("station_id") == "USW00023042").orderBy(F.col("date").desc()).limit(10))

# COMMAND ----------

# Check 3: per station, how complete the record is
display(table.groupBy("station_id", "station_name", "miles_from_lubbock")
        .agg(F.count("*").alias("days"),
             F.min("date").alias("first_date"), F.max("date").alias("last_date"),
             F.round(100 * F.avg(F.col("high_f").isNotNull().cast("int")), 1).alias("pct_days_with_high"),
             F.round(100 * F.avg(F.col("low_f").isNotNull().cast("int")), 1).alias("pct_days_with_low"))
        .orderBy("miles_from_lubbock"))
