"""Forecast API: tomorrow's high and a heat-stress flag for 33 West Texas stations.

Runs from the files in artifacts/ (exported by notebooks/11_export_model.py): the trained LSTM
and a snapshot of each station's recent weather. It does not fetch live weather, so every
answer says which day its data runs through.

Run locally:  uvicorn app:app --reload   then open http://127.0.0.1:8000/docs
"""

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

import forecast_model as fm

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MAX_AGE_DAYS = 14        # older station data is not a forecast for "tomorrow" any more
TEST_MAE_F = 5.87        # LSTM average error on the test years 2022+ (notebooks/10_compare)
MODEL_NAME = "PyTorch LSTM"


def load_snapshot(folder=ARTIFACTS):
    """Load the model and data, and work out each station's newest forecast once."""
    forecaster = fm.Forecaster.load(folder)
    stations = json.loads((folder / "stations.json").read_text())
    recent = pd.read_csv(folder / "recent_weather.csv", parse_dates=["date"])
    snapshot_day = recent["date"].max().date()

    forecasts = {}
    for st in stations:
        rows = recent[recent["station_id"] == st["station_id"]]
        newest = None
        for day in sorted(rows["date"], reverse=True):
            feats = fm.features_for_day(rows, day, st["lat"], st["lon"])
            if feats:
                newest = feats
                break
        forecasts[st["station_id"]] = build_answer(st, newest, forecaster, snapshot_day)
    return stations, forecasts, snapshot_day


def build_answer(st, feats, forecaster, snapshot_day):
    base = {"station_id": st["station_id"], "station_name": st["station_name"],
            "snapshot_date": str(snapshot_day)}
    if feats is None or (snapshot_day - feats["date"]) > timedelta(days=MAX_AGE_DAYS):
        last_full = str(feats["date"]) if feats else None
        return {**base, "status": "no_recent_data", "data_through": last_full,
                "message": "This station has no complete week of recent highs and lows, so there is no forecast."}
    high = round(float(forecaster.predict([feats])[0]), 1)
    return {**base, "status": "ok",
            "data_through": str(feats["date"]),
            "forecast_for": str(feats["date"] + timedelta(days=1)),
            "forecast_high_f": high,
            "heat_stress": forecaster.is_hot(high),
            "heat_line_f": forecaster.flag_line,
            "typical_error_f": TEST_MAE_F,
            "model": MODEL_NAME}


STATIONS, FORECASTS, SNAPSHOT_DAY = load_snapshot()
BY_ID = {s["station_id"]: s for s in STATIONS}

app = FastAPI(
    title="West Texas Weather Forecast",
    version="1.0",
    description=("Tomorrow's high temperature and a heat-stress flag for 33 NOAA stations within "
                 f"100 miles of Lubbock, Texas. Data snapshot through {SNAPSHOT_DAY}."),
)


@app.get("/health", summary="Is the API up")
def health():
    return {"status": "ok", "snapshot_date": str(SNAPSHOT_DAY)}


@app.get("/stations", summary="All stations, nearest to Lubbock first")
def stations():
    return [{"station_id": s["station_id"], "station_name": s["station_name"],
             "lat": s["lat"], "lon": s["lon"], "miles_from_lubbock": round(s["miles_from_lubbock"], 1),
             "first_date": s["first_date"], "last_date": s["last_date"],
             "has_forecast": FORECASTS[s["station_id"]]["status"] == "ok"}
            for s in STATIONS]


@app.get("/forecast", summary="Tomorrow's high and heat-stress flag for one station")
def forecast(station: str = Query(..., description="Station id from /stations, e.g. USW00023042 (Lubbock airport)")):
    sid = station.strip().upper()
    if sid not in BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown station '{station}'. See /stations for valid ids.")
    return FORECASTS[sid]
