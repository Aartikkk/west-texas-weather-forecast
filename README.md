# West Texas Weather Forecast

Forecasts next-day high temperature and heat-stress days for West Texas from NOAA daily weather records.

## What it does now

- `download.py` downloads the daily weather file for one NOAA station (default: Lubbock airport, `USW00023042`) from NOAA's public data on AWS.
- `clean.py` turns the raw file into one row per day (`date`, `high_f`, `low_f`, `rain_in`), drops values that failed NOAA quality checks, and draws a chart of the last 5 years.
- `ingest.py` picks NOAA stations within 100 miles of Lubbock that have daily highs and lows since 1990 or earlier, and copies their full history plus recent data (from NOAA's yearly files) into an S3 bucket under `raw/`, and copies the same files into the Databricks Volume `/Volumes/workspace/weather/raw/`.
- `notebooks/01_check_raw_volume.py` (runs in Databricks) reads the raw files with Spark and shows rows and date range per station.
- `quality.py` holds the rules for impossible values (temperatures outside −30 to 125 °F, high below low, rain outside 0 to 15 in).
- `metrics.py` scores forecasts (MAE, RMSE, heat-stress recall and precision).
- `tests/` checks the unit conversions, the daily reshape, the distance math, the station selection, the quality rules and the scoring.
- GitHub Actions (`.github/workflows/ci.yml`) runs the linter (ruff) and the tests on every push.

## Databricks pipeline (PySpark + Delta tables)

The notebooks in `notebooks/` run in order in Databricks. Each one writes a Delta table in `workspace.weather`, following the bronze → silver → gold (medallion) pattern: raw data first, then cleaned, then ready to use.

| Notebook | Table | What it does |
|---|---|---|
| `02_bronze.py` | `bronze_observations` | Loads every raw file unchanged (all text) and adds the source file name and load time. 5,915,968 rows. |
| `03_silver.py` | `silver_observations` | Keeps daily high, low and rain; drops rows that failed NOAA quality checks; removes rows that appear in both the per-station and yearly files; converts to dates, °F and inches. |
| `04_gold.py` | `gold_daily_weather` | One row per station per day (high, low, rain) with station name, location and distance from Lubbock. Impossible values are set to empty. 33 stations, from 1893. |
| `05_quality_checks.py` | — | Nine checks on the gold table (one row per station per day, value ranges, high not below low, no future dates, 33 stations). Stops with an error if any check fails. |
| `06_features.py` | `features_daily` | Training table from 1990: highs and lows of the last 7 calendar days, 7- and 30-day averages, season, and tomorrow's high as the target. Split by time: train 1990–2018, validation 2019–2021, test 2022 onward. About 381,000 rows. |

## Forecast models (scikit-learn, PyTorch, MLflow)

Notebooks 07–10 train and compare three ways to forecast tomorrow's high. Every run (settings, scores, model file) is logged in the MLflow experiment `weather-forecast`. Models learn only from 1990–2018, the validation years (2019–2021) are used to choose settings, and the test years (2022 onward) are scored once at the end.

| Notebook | What it does |
|---|---|
| `07_baseline.py` | Baseline rule: tomorrow's high = today's high. |
| `08_random_forest.py` | scikit-learn Random Forest on 25 features (last 7 days, averages, rain, season, location). |
| `09_lstm.py` | PyTorch LSTM that reads the last 8 days in order and predicts the change from today's high; stops training when validation stops improving. |
| `10_compare.py` | Chooses each model's heat-flag line on validation, picks the final model, and scores all three on the test years once. Uses `metrics.py`. |

`metrics.py` scores every model the same way: MAE and RMSE in °F, and heat-stress recall and precision (a heat-stress day is a high of 95 °F or more; the flag line is the forecast value that raises the flag).

**Test results (2022 to Nov 2026):**

| Model | MAE (°F) | RMSE (°F) | Heat recall | Heat precision | Flag line |
|---|---|---|---|---|---|
| Baseline | 6.88 | 9.61 | 0.830 | 0.744 | 93.5 °F |
| Random Forest | 6.08 | 8.13 | 0.809 | 0.781 | 92.5 °F |
| **LSTM (final)** | **5.87** | **8.12** | **0.817** | **0.774** | 93.0 °F |

The LSTM's average error is 14.7% lower than the baseline's.

The notebooks run from a Databricks Git folder linked to this repo, so they import `metrics.py` directly. After a push, pull the Git folder in Databricks to get the new code.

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
