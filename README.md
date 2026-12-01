# West Texas Weather Forecast

Forecasts next-day high temperature and heat-stress days for West Texas from NOAA daily weather records, and answers questions about a forecast from crop heat-stress guides.

**Live site:** https://west-texas-weather.onrender.com (free hosting: the first visit after a quiet spell takes about a minute to wake up)

## What it does now

- `download.py` downloads the daily weather file for one NOAA station (default: Lubbock airport, `USW00023042`) from NOAA's public data on AWS.
- `clean.py` turns the raw file into one row per day (`date`, `high_f`, `low_f`, `rain_in`), drops values that failed NOAA quality checks, and draws a chart of the last 5 years.
- `ingest.py` picks NOAA stations within 100 miles of Lubbock that have daily highs and lows since 1990 or earlier, and copies their full history plus recent data (from NOAA's yearly files) into an S3 bucket under `raw/`, and copies the same files into the Databricks Volume `/Volumes/workspace/weather/raw/`.
- `notebooks/01_check_raw_volume.py` (runs in Databricks) reads the raw files with Spark and shows rows and date range per station.
- `quality.py` holds the rules for impossible values (temperatures outside −30 to 125 °F, high below low, rain outside 0 to 15 in).
- `metrics.py` scores forecasts (MAE, RMSE, heat-stress recall and precision).
- `rag_build.py`, `rag.py`, `rag_eval.py` and `assistant.py` are the question assistant (see [Question assistant](#question-assistant-rag)).
- `tests/` checks the unit conversions, the daily reshape, the distance math, the station selection, the quality rules, the scoring, the guide search and the assistant (with a fake Claude client, so no API key is needed).
- GitHub Actions (`.github/workflows/ci.yml`) runs the linter (ruff) and the tests on every push, builds the Docker image, and deploys pushes to `main` (see [Deployment](#deployment)).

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

## Web app and API (FastAPI)

`notebooks/11_export_model.py` saves the final LSTM and the data the app needs into `artifacts/`: model weights, scaling numbers, station list, each station's recent weather, and every test-year forecast next to the real high. `forecast_model.py` loads the model and gives the same forecast on a laptop as in Databricks.

`app.py` serves the API and the web page from those files. It does not fetch live weather, so every answer says which day its data runs through.

| Route | What it returns |
|---|---|
| `/` | Web page, **Forecast**: map of stations coloured by real high or forecast miss, the chosen station's forecast vs the real high, and the Ask box |
| `/look-back` | Web page, **Look back**: timeline of every test day with Play, the chart around the chosen day, all stations that day |
| `/accuracy` | Web page, **Accuracy**: the three models compared on the test years, and a calendar of daily misses |
| `/stations` | All 33 stations, nearest to Lubbock first |
| `/forecast?station=<id>` | Tomorrow's high and heat-stress flag for one station (or `no_recent_data`) |
| `/history`, `/timeline`, `/day`, `/notable`, `/test-forecasts` | Test-year forecasts vs real highs, used by the web page |
| `POST /ask` | Answer a question about one station's forecast from the crop guides, with sources (see below) |
| `/guides` | The 6 guides the assistant reads |
| `/health` | Is the app up |
| `/docs` | Interactive API docs |

## Question assistant (RAG)

The Ask box on the Forecast page answers questions such as "Will this heat hurt cotton at bloom?" about the forecast on screen. Answers come only from 6 crop heat-stress guides (University of Arizona, Texas A&M AgriLife, Frontiers in Plant Science, USDA ERS, University of Minnesota Extension), listed in `rag/sources.csv`.

```mermaid
flowchart LR
    Q[Question + station + day] --> S[Search the guides<br/>BM25 keywords, top 4 passages]
    F[Forecast for that day<br/>from the LSTM] --> P[Prompt]
    S --> P
    P --> C[Claude Haiku 5.5]
    C --> A[Short answer with<br/>numbered sources]
```

| Step | Files | What happens |
|---|---|---|
| 1. Get the guides | `tools/download_guides.py` | Downloads each guide in `rag/sources.csv` to `data/guides/` (not committed). |
| 2. Build the index | `rag_build.py`, `tools/build_rag_index.py` | Cleans the text, keeps the part between each guide's start and end markers, and cuts it into about 160-word passages with one sentence of overlap. Saves 97 passages and a FAISS index of their embeddings (BAAI/bge-small-en-v1.5) in `artifacts/rag/`. |
| 3. Measure the search | `rag_eval.py`, `tools/eval_retrieval.py`, `rag/eval_questions.csv` | 17 test questions, each with the guide and exact phrase that answers it. Meaning search (embeddings) finds the right passage in its top 3 for 76% of questions, keyword search (BM25) for 71%; both find the right guide 100% of the time. |
| 4. Answer | `rag.py`, `assistant.py`, `app.py` | `POST /ask` searches the passages, sends the best 4 and the station's forecast to Claude Haiku 5.5, and returns the answer and its sources. The prompt allows only the forecast and the passages, asks for numbered citations, and says to admit when the guides do not answer. |

The live site uses keyword search: the embedding model needs about 280 MB more memory, and the free Render server has 512 MB. Keyword search keeps the app near 265 MB and still finds the right guide every time.

Because the site is public, `/ask` takes 20 questions per visitor and 300 in total per day (counted in memory, reset each day). Questions longer than 300 characters are refused.

## Docker

The `Dockerfile` builds a small image with only what the app needs to run (`requirements-app.txt`, the app and assistant code, `artifacts/` and `static/`). It runs as a normal user and listens on the `PORT` setting (8000 by default).

```bash
docker build -t west-texas-weather .
docker run -p 8000:8000 --env-file .env west-texas-weather     # then open http://127.0.0.1:8000
```

## Deployment

Every push to `main` goes through these GitHub Actions jobs. Each one runs only if the one before it passed:

1. **test**: ruff linter and pytest
2. **docker**: builds the image, starts it, and checks that `/health` answers
3. **publish**: pushes the image to GitHub Container Registry (`ghcr.io/aartikkk/west-texas-weather-forecast`, tagged `latest` and the commit ID), then calls a Render deploy hook (stored as the `RENDER_DEPLOY_HOOK` secret). Render pulls the new image and puts it live.

The Claude API key is set on Render as the `ANTHROPIC_API_KEY` environment variable. Without it the site still works, and the Ask box says the assistant is not available.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python download.py              # saves data/raw/USW00023042.csv
python clean.py                 # saves data/clean/USW00023042_daily.csv and chart.png
pytest                          # runs the tests
python ingest.py                # copies Lubbock-area stations to S3 and Databricks (needs .env, below)
uvicorn app:app --reload        # web page at http://127.0.0.1:8000, API docs at /docs

python tools/download_guides.py    # question assistant: download the guides
python tools/build_rag_index.py    # build artifacts/rag/
python tools/eval_retrieval.py     # score the search on rag/eval_questions.csv
python tools/ask_live.py           # ask the real assistant two questions (needs ANTHROPIC_API_KEY)
```

`ingest.py` and the app read these settings from a `.env` file (not committed):

```
AWS_PROFILE=<profile in ~/.aws/credentials>
WEATHER_BUCKET=<your S3 bucket name>
DATABRICKS_PROFILE=<profile from `databricks auth login`>
ANTHROPIC_API_KEY=<Claude API key, only for the Ask box>
```

## Data

NOAA Global Historical Climatology Network Daily (GHCN-D), public bucket `noaa-ghcn-pds`. Temperatures come in tenths of °C and rain in tenths of mm; `clean.py` converts them to °F and inches.
