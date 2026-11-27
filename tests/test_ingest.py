import pandas as pd
import pytest

from ingest import miles_between, pick_stations


def test_miles_between_lubbock_and_amarillo():
    # Lubbock to Amarillo is about 110 miles in a straight line
    assert miles_between(33.58, -101.86, 35.22, -101.83) == pytest.approx(113, abs=3)


def test_pick_stations_keeps_only_near_long_records_with_high_and_low():
    stations = pd.DataFrame({
        "id": ["NEAR_GOOD", "NEAR_SHORT", "NEAR_NO_TMIN", "FAR_GOOD"],
        "lat": [33.6, 33.6, 33.6, 40.0],
        "lon": [-101.9, -101.9, -101.9, -101.9],
        "state": ["TX"] * 4,
        "name": ["a", "b", "c", "d"],
    })
    inventory = pd.DataFrame({
        "id": ["NEAR_GOOD", "NEAR_GOOD", "NEAR_SHORT", "NEAR_SHORT", "NEAR_NO_TMIN", "FAR_GOOD", "FAR_GOOD"],
        "element": ["TMAX", "TMIN", "TMAX", "TMIN", "TMAX", "TMAX", "TMIN"],
        "first_year": [1950, 1950, 2010, 2010, 1950, 1950, 1950],
        "last_year": [2026, 2026, 2026, 2026, 2026, 2026, 2026],
    })
    assert list(pick_stations(stations, inventory)["id"]) == ["NEAR_GOOD"]
