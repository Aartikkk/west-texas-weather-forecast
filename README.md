# West Texas Weather Forecast

Forecasts next-day high temperature and heat-stress days for West Texas from NOAA daily weather records.

## What it does now

- `download.py` downloads the daily weather file for one NOAA station (default: Lubbock airport, `USW00023042`) from NOAA's public data on AWS.
- `clean.py` turns the raw file into one row per day (`date`, `high_f`, `low_f`, `rain_in`), drops values that failed NOAA quality checks, and draws a chart of the last 5 years.
- `tests/` checks the unit conversions and the daily reshape.
- GitHub Actions (`.github/workflows/ci.yml`) runs the linter (ruff) and the tests on every push.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python download.py              # saves data/raw/USW00023042.csv
python clean.py                 # saves data/clean/USW00023042_daily.csv and chart.png
pytest                          # runs the tests
```

## Data

NOAA Global Historical Climatology Network Daily (GHCN-D), public bucket `noaa-ghcn-pds`. Temperatures come in tenths of °C and rain in tenths of mm; `clean.py` converts them to °F and inches.
