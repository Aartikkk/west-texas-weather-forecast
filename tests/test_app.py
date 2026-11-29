from datetime import date, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as api

client = TestClient(api.app)
LUBBOCK = "USW00023042"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_stations_lists_all_33_nearest_first():
    r = client.get("/stations")
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) == 33
    miles = [s["miles_from_lubbock"] for s in rows]
    assert miles == sorted(miles)
    assert {"station_id", "station_name", "lat", "lon", "last_date", "has_forecast"} <= set(rows[0])


def test_forecast_for_lubbock():
    r = client.get("/forecast", params={"station": LUBBOCK})
    assert r.status_code == 200
    f = r.json()
    assert f["status"] == "ok"
    assert date.fromisoformat(f["forecast_for"]) == date.fromisoformat(f["data_through"]) + timedelta(days=1)
    assert -30 <= f["forecast_high_f"] <= 125
    assert f["heat_stress"] == (f["forecast_high_f"] >= f["heat_line_f"])


def test_forecast_matches_databricks_check_file():
    checks = pd.read_csv(api.ARTIFACTS / "check_forecasts.csv").set_index("station_id")
    f = client.get("/forecast", params={"station": LUBBOCK}).json()
    assert f["data_through"] == checks.at[LUBBOCK, "date"]
    assert f["forecast_high_f"] == pytest.approx(checks.at[LUBBOCK, "forecast_high"], abs=0.05)


def test_station_id_is_not_case_sensitive():
    assert client.get("/forecast", params={"station": LUBBOCK.lower()}).json()["station_id"] == LUBBOCK


def test_unknown_station_is_404_with_clear_message():
    r = client.get("/forecast", params={"station": "NOPE123"})
    assert r.status_code == 404
    assert "Unknown station" in r.json()["detail"]


def test_missing_station_parameter_is_422():
    assert client.get("/forecast").status_code == 422


def test_station_without_a_full_week_says_no_recent_data():
    jayton = client.get("/forecast", params={"station": "USC00414570"}).json()
    assert jayton["status"] == "no_recent_data"
    assert "forecast_high_f" not in jayton
    assert jayton["message"]


def test_old_data_is_not_called_a_forecast():
    for s in client.get("/stations").json():
        f = client.get("/forecast", params={"station": s["station_id"]}).json()
        assert s["has_forecast"] == (f["status"] == "ok")
        if f["status"] == "ok":
            age = date.fromisoformat(f["snapshot_date"]) - date.fromisoformat(f["data_through"])
            assert age <= timedelta(days=api.MAX_AGE_DAYS)


def test_display_names_are_readable():
    assert api.display_name("MULESHOE NWR") == "Muleshoe NWR"
    assert api.display_name("MULESHOE #1") == "Muleshoe #1"
    assert api.display_name("HOBBS FAA") == "Hobbs FAA"
    assert client.get("/forecast", params={"station": LUBBOCK}).json()["station_name"] == "Lubbock"


def test_history_defaults_to_last_90_in_date_order():
    h = client.get("/history", params={"station": LUBBOCK}).json()
    assert h["heat_line_f"] == 93.0 and h["heat_day_f"] == 95.0
    days = [row["forecast_for"] for row in h["rows"]]
    assert 0 < len(days) <= 90 and days == sorted(days)
    assert {"forecast_high_f", "actual_high_f"} <= set(h["rows"][0])


def test_history_date_window():
    last = client.get("/timeline").json()["last_date"]
    h = client.get("/history", params={"station": LUBBOCK, "start": last, "end": last}).json()
    assert all(r["forecast_for"] == last for r in h["rows"])
    assert client.get("/history", params={"station": LUBBOCK, "start": "not a date"}).status_code == 422


def test_timeline_covers_test_days_in_order():
    t = client.get("/timeline").json()
    dates = [d["date"] for d in t["days"]]
    assert dates == sorted(dates) and dates[0] == t["first_date"] and dates[-1] == t["last_date"]
    assert {"reporting", "mean_high_f", "mean_abs_miss_f", "heat_days", "caught"} <= set(t["days"][0])


def test_day_lists_every_reporting_station():
    last = client.get("/timeline").json()["last_date"]
    d = client.get("/day", params={"date": last}).json()
    assert d["reporting"] == len(d["stations"]) > 0
    row = d["stations"][0]
    assert row["miss_f"] == round(row["forecast_high_f"] - row["actual_high_f"], 1)
    assert row["outcome"] in {"caught", "missed", "false_alarm", "none"}


def test_day_outside_test_years_is_404():
    assert client.get("/day", params={"date": "2019-01-01"}).status_code == 404
    assert client.get("/day", params={"date": "nope"}).status_code == 422


def test_notable_days_are_real_days():
    t = client.get("/timeline").json()
    dates = {d["date"] for d in t["days"]}
    notes = client.get("/notable").json()
    assert notes and all(n["date"] in dates and n["title"] and n["detail"] for n in notes)


def test_compact_download_matches_day_route():
    c = client.get("/test-forecasts").json()
    last = client.get("/timeline").json()["last_date"]
    d = client.get("/day", params={"date": last}).json()
    offset = (date.fromisoformat(last) - date.fromisoformat(c["start"])).days
    one = d["stations"][0]
    rows = [r for r in c["stations"][one["station_id"]] if r[0] == offset]
    assert rows == [[offset, one["forecast_high_f"], one["actual_high_f"]]]


def test_history_unknown_station_is_404():
    assert client.get("/history", params={"station": "NOPE123"}).status_code == 404


def test_page_is_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_page_links_carry_a_version_stamp():
    html = client.get("/").text
    assert "__V__" not in html
    assert f"/static/app.js?v={api.ASSET_VERSION}" in html
