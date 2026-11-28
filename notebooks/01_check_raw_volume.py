# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Check the raw weather files in the Databricks Volume
# MAGIC `ingest.py` (run on a laptop) copies the raw NOAA files to S3 and to
# MAGIC `/Volumes/workspace/weather/raw/`. This notebook checks that Spark can read them.

# COMMAND ----------

VOLUME_PATH = "/Volumes/workspace/weather/raw"

stations = spark.read.option("header", True).csv(f"{VOLUME_PATH}/stations.csv")
raw = (spark.read.option("header", True)
       .csv([f"{VOLUME_PATH}/by_station/", f"{VOLUME_PATH}/by_year/"]))

print(f"{stations.count()} stations, {raw.count():,} raw rows")

# COMMAND ----------

# Rows per station, newest date per station
from pyspark.sql import functions as F

display(raw.groupBy("ID")
        .agg(F.count("*").alias("rows"), F.min("DATE").alias("first_date"), F.max("DATE").alias("last_date"))
        .join(stations.select(F.col("id").alias("ID"), "name", "miles"), "ID")
        .orderBy(F.col("miles").cast("double")))
