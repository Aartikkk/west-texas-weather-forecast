# West Texas Weather Forecast

Forecasts next-day high temperature and heat-stress days for West Texas from NOAA daily weather records.

## What it does now

- `download.py` downloads the daily weather file for one NOAA station (default: Lubbock airport, `USW00023042`) from NOAA's public data on AWS.
- `clean.py` turns the raw file into one row per day (`date`, `high_f`, `low_f`, `rain_in`), drops values that failed NOAA quality checks, and draws a chart of the last 5 years.
- `ingest.py` picks NOAA stations within 100 miles of Lubbock that have daily highs and lows since 1990 or earlier, and copies their full history plus recent data (from NOAA's yearly files) into an S3 bucket under `raw/`, and copies the same files into the Databricks Volume `/Volumes/workspace/weather/raw/`.
- `notebooks/01_check_raw_volume.py` (runs in Databricks) reads the raw files with Spark and shows rows and date range per station.
- `tests/` checks the unit conversions, the daily reshape, the distance math and the station selection.
- GitHub Actions (`.github/workflows/ci.yml`) runs the linter (ruff) and the tests on every push.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python download.py              # saves data/raw/USW00023042.csv
python clean.py                 # saves data/clean/USW00023042_daily.csv and chart.png
pytest                          # runs the tests
python ingest.py                # copies Lubbock-area stations to S3 and Databricks (needs .env, below)
```

`ingest.py` reads three settings from a `.env` file (not committed):

```
AWS_PROFILE=<profile in ~/.aws/credentials>
WEATHER_BUCKET=<your S3 bucket name>
DATABRICKS_PROFILE=<profile from `databricks auth login`>
```

## Data

NOAA Global Historical Climatology Network Daily (GHCN-D), public bucket `noaa-ghcn-pds`. Temperatures come in tenths of °C and rain in tenths of mm; `clean.py` converts them to °F and inches.
