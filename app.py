"""Forecast API: tomorrow's high and a heat-stress flag for 33 West Texas stations.

Runs from the files in artifacts/ (exported by notebooks/11_export_model.py): the trained LSTM
and a snapshot of each station's recent weather. It does not fetch live weather, so every
answer says which day its data runs through.

Run locally:  uvicorn app:app --reload   then open http://127.0.0.1:8000/docs
"""

import json
import os
from collections import Counter
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import assistant
import forecast_model as fm
import timeline as tl

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
STATIC = ROOT / "static"
MAX_AGE_DAYS = 14        # older station data is not a forecast for "tomorrow" any more
TEST_MAE_F = 5.87        # LSTM average error on the test years 2022+ (notebooks/10_compare)
MODEL_NAME = "PyTorch LSTM"


KEEP_UPPER = {"NWR", "FAA", "AP", "INTL"}


def display_name(raw):
    """NOAA names are upper case ("MULESHOE NWR"); show them as "Muleshoe NWR"."""
    return " ".join(w if w in KEEP_UPPER or not w.isalpha() else w.capitalize() for w in raw.split())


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
    base = {"station_id": st["station_id"], "station_name": display_name(st["station_name"]),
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
HEAT_LINE_F = json.loads((ARTIFACTS / "scaling.json").read_text())["flag_line_f"]
HEAT_DAY_F = tl.HEAT_DAY_F
TEST = tl.load(ARTIFACTS / "test_forecasts.csv", HEAT_LINE_F)
DAYS = tl.daily_summary(TEST)
DATES = set(DAYS["date"])
NOTABLE = tl.notable_days(DAYS)
COMPACT = tl.compact(TEST)

app = FastAPI(
    title="West Texas Weather Forecast",
    version="1.0",
    description=("Tomorrow's high temperature and a heat-stress flag for 33 NOAA stations within "
                 f"100 miles of Lubbock, Texas. Data snapshot through {SNAPSHOT_DAY}. "
                 "The /timeline, /day, /notable and /history routes cover every forecast on the "
                 "test years (2022 on), compared with the real high."),
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.get("/health", summary="Is the API up")
def health():
    return {"status": "ok", "snapshot_date": str(SNAPSHOT_DAY)}


@app.get("/stations", summary="All stations, nearest to Lubbock first")
def stations():
    return [{"station_id": s["station_id"], "station_name": display_name(s["station_name"]),
             "lat": s["lat"], "lon": s["lon"], "miles_from_lubbock": round(s["miles_from_lubbock"], 1),
             "first_date": s["first_date"], "last_date": s["last_date"],
             "has_forecast": FORECASTS[s["station_id"]]["status"] == "ok"}
            for s in STATIONS]


STATION_QUERY = Query(..., description="Station id from /stations, e.g. USW00023042 (Lubbock airport)")


def known_station(station):
    sid = station.strip().upper()
    if sid not in BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown station '{station}'. See /stations for valid ids.")
    return sid


@app.get("/forecast", summary="Tomorrow's high and heat-stress flag for one station")
def forecast(station: str = STATION_QUERY):
    return FORECASTS[known_station(station)]


def check_date(value, name):
    try:
        return str(pd.Timestamp(value).date())
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail=f"{name} must be a date like 2025-07-14") from None


@app.get("/history", summary="One station's test-year forecasts vs the real high (last 90 unless start/end given)")
def history(station: str = STATION_QUERY,
            start: str | None = Query(None, description="First day, e.g. 2025-06-01"),
            end: str | None = Query(None, description="Last day, e.g. 2025-08-31")):
    sid = known_station(station)
    rows = TEST[TEST["station_id"] == sid]
    if start or end:
        if start:
            rows = rows[rows["forecast_for"] >= check_date(start, "start")]
        if end:
            rows = rows[rows["forecast_for"] <= check_date(end, "end")]
    else:
        rows = rows.tail(90)
    return {"station_id": sid, "heat_line_f": HEAT_LINE_F, "heat_day_f": HEAT_DAY_F,
            "rows": [{"forecast_for": r.forecast_for, "forecast_high_f": round(float(r.forecast_high), 1),
                      "actual_high_f": round(float(r.actual_high), 1)} for r in rows.itertuples(index=False)]}


@app.get("/timeline", summary="Every test-year day across all stations: average real high, miss and heat days")
def timeline_days():
    return {"heat_line_f": HEAT_LINE_F, "heat_day_f": HEAT_DAY_F,
            "first_date": DAYS["date"].iloc[0], "last_date": DAYS["date"].iloc[-1],
            "days": DAYS.to_dict(orient="records")}


@app.get("/day", summary="All stations on one test-year day: forecast vs real high and how the heat flag did")
def day(date: str = Query(..., description="A day from /timeline, e.g. 2025-07-14")):
    d = check_date(date, "date")
    if d not in DATES:
        raise HTTPException(status_code=404, detail=f"No forecasts on {d}. See /timeline for the days covered.")
    summary = DAYS[DAYS["date"] == d].iloc[0].to_dict()
    return {**summary, "heat_line_f": HEAT_LINE_F, "heat_day_f": HEAT_DAY_F, "stations": tl.day_rows(TEST, d)}


@app.get("/notable", summary="A few test-year days worth a look: hottest, longest heat wave, worst and best forecasts")
def notable():
    return NOTABLE


@app.get("/test-forecasts", summary="Every test-year forecast in one compact download (used by the web page)")
def test_forecasts():
    return COMPACT


def forecast_after(sid, today):
    """The model's forecast for the day after `today` (a test-year day), shaped like /forecast."""
    tomorrow = str((pd.Timestamp(today) + timedelta(days=1)).date())
    rows = TEST[(TEST["station_id"] == sid) & (TEST["forecast_for"] == tomorrow)]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"No forecast for the day after {today} at this station.")
    high = round(float(rows["forecast_high"].iloc[0]), 1)
    return {"station_id": sid, "station_name": display_name(BY_ID[sid]["station_name"]), "status": "ok",
            "data_through": today, "forecast_for": tomorrow, "forecast_high_f": high,
            "heat_stress": high >= HEAT_LINE_F, "heat_line_f": HEAT_LINE_F,
            "typical_error_f": TEST_MAE_F, "model": MODEL_NAME}


# The guide search and the Claude client are made on the first question. Tests replace them with fakes.
_assistant = {"search": None, "client": None}


def guide_search():
    if _assistant["search"] is None:
        import rag

        _assistant["search"] = rag.GuideSearch.load(keywords_only=True)
    return _assistant["search"]


def claude_client():
    if _assistant["client"] is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise HTTPException(status_code=503, detail="The question assistant is not set up on this server.")
        import anthropic

        _assistant["client"] = anthropic.Anthropic(timeout=30.0, max_retries=1)
    return _assistant["client"]


# The site is public, so questions are capped per day (counted in memory; a restart resets them).
DAILY_LIMIT_PER_VISITOR = 20
DAILY_LIMIT_SITE = 300
_asked = {"day": None, "site": 0, "by_visitor": Counter()}


def visitor_id(request):
    """Render sits behind a proxy, so the visitor's address is the first X-Forwarded-For entry."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def count_question(request):
    today = Date.today()
    if _asked["day"] != today:
        _asked.update(day=today, site=0, by_visitor=Counter())
    who = visitor_id(request)
    if _asked["by_visitor"][who] >= DAILY_LIMIT_PER_VISITOR or _asked["site"] >= DAILY_LIMIT_SITE:
        raise HTTPException(status_code=429, detail="Today's question limit is used up. Please try again tomorrow.")
    _asked["by_visitor"][who] += 1
    _asked["site"] += 1


def load_guides(folder=ARTIFACTS / "rag"):
    seen = {}
    for line in (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        seen.setdefault(c["source_id"], {k: c[k] for k in ("title", "publisher", "year", "crop", "url")})
    return list(seen.values())


GUIDES = load_guides()


@app.get("/guides", summary="The crop heat-stress guides the question assistant reads")
def guides():
    return GUIDES


class Question(BaseModel):
    question: str = Field(..., description="e.g. Will tomorrow's heat hurt cotton at bloom?")
    station: str = Field(..., description="Station id from /stations, e.g. USW00023042")
    date: str | None = Field(None, description="Treat this test-year day as today (the page's chosen day). "
                                               "Leave out to use the newest forecast.")


@app.post("/ask", summary="Ask the crop heat-stress guides about tomorrow's forecast at one station")
def ask(body: Question, request: Request):
    import anthropic

    sid = known_station(body.station)
    forecast = forecast_after(sid, check_date(body.date, "date")) if body.date else FORECASTS[sid]
    try:
        assistant.clean_question(body.question)
        count_question(request)
        return assistant.ask(body.question, forecast, guide_search(), claude_client())
    except assistant.AskError as e:
        raise HTTPException(status_code=422, detail=str(e)) from None
    except anthropic.RateLimitError:
        raise HTTPException(status_code=503, detail="Too many questions right now. Try again in a minute.") from None
    except (anthropic.APIStatusError, anthropic.APIConnectionError):
        raise HTTPException(status_code=502, detail="The assistant is not answering right now. Try again later.") from None


# The web page: static/index.html at "/", its files under /static
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# A version stamp on the page's script and style links, so browsers fetch new files after an update
ASSET_VERSION = str(int(max((STATIC / f).stat().st_mtime for f in ("app.js", "style.css"))))
PAGE = (STATIC / "index.html").read_text(encoding="utf-8").replace("__V__", ASSET_VERSION)


@app.get("/", include_in_schema=False)
@app.get("/look-back", include_in_schema=False)
@app.get("/accuracy", include_in_schema=False)
def page():
    return HTMLResponse(PAGE, headers={"Cache-Control": "no-cache"})
