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
