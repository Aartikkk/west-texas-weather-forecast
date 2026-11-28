# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Bronze: raw weather rows as a Delta table
# MAGIC Loads every raw NOAA file from the Volume into one Delta table, **unchanged**.
# MAGIC All columns stay text (no cleaning yet). Two columns are added:
# MAGIC `source_file` (which file the row came from) and `ingested_at` (when it was loaded).

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

VOLUME_PATH = "/Volumes/workspace/weather/raw"
TABLE = "workspace.weather.bronze_observations"

COLUMNS = ["ID", "DATE", "ELEMENT", "DATA_VALUE", "M_FLAG", "Q_FLAG", "S_FLAG", "OBS_TIME"]
schema = StructType([StructField(c, StringType()) for c in COLUMNS])

# COMMAND ----------

raw = (spark.read.option("header", True).schema(schema)
       .csv([f"{VOLUME_PATH}/by_station/", f"{VOLUME_PATH}/by_year/"]))

bronze = (raw
          .withColumn("source_file", F.col("_metadata.file_name"))
          .withColumn("ingested_at", F.current_timestamp()))

(bronze.write.format("delta")
 .mode("overwrite")
 .option("overwriteSchema", True)
 .saveAsTable(TABLE))

# COMMAND ----------

# Check: the table should have the same number of rows as the raw files (5,915,968)
table = spark.table(TABLE)
print(f"{TABLE}: {table.count():,} rows")

display(table.groupBy(F.when(F.col("source_file").rlike("^20[0-9]{2}\\.csv$"), "by_year")
                      .otherwise("by_station").alias("source"))
        .agg(F.count("*").alias("rows"), F.countDistinct("ID").alias("stations"))
        .orderBy("source"))
