"""Copy NOAA daily weather for stations near Lubbock into your S3 bucket.

1. Pick stations within RADIUS_MILES of Lubbock with long temperature records.
2. Upload each station's full history to s3://<bucket>/raw/by_station/.
3. Upload recent data from NOAA's yearly files (filtered to those stations)
   to s3://<bucket>/raw/by_year/, because the per-station files lag behind.
4. Copy the same files into the Databricks Volume /Volumes/workspace/weather/raw/
   (Databricks Free Edition cannot read a private S3 bucket directly).
"""
import math
import os
import sys
import urllib.request
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv

NOAA = "https://noaa-ghcn-pds.s3.amazonaws.com"
LUBBOCK = (33.5779, -101.8552)
RADIUS_MILES = 100
FIRST_YEAR_BY = 1990   # station must have data starting this year or earlier
LAST_YEAR_FROM = 2024  # ...and still be reporting
RECENT_YEARS = [2025, 2026]
RAW = Path("data/raw")
VOLUME = "/Volumes/workspace/weather/raw"
COLUMNS = ["ID", "DATE", "ELEMENT", "DATA_VALUE", "M_FLAG", "Q_FLAG", "S_FLAG", "OBS_TIME"]


def miles_between(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(a))


def read_stations(path) -> pd.DataFrame:
    return pd.read_fwf(path, colspecs=[(0, 11), (12, 20), (21, 30), (38, 40), (41, 71)],
                       names=["id", "lat", "lon", "state", "name"], header=None)


def read_inventory(path) -> pd.DataFrame:
    return pd.read_fwf(path, colspecs=[(0, 11), (31, 35), (36, 40), (41, 45)],
                       names=["id", "element", "first_year", "last_year"], header=None)


def pick_stations(stations: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    """Stations near Lubbock that recorded daily high and low from FIRST_YEAR_BY to LAST_YEAR_FROM."""
    temps = inventory[inventory["element"].isin(["TMAX", "TMIN"])]
    good = temps[(temps["first_year"] <= FIRST_YEAR_BY) & (temps["last_year"] >= LAST_YEAR_FROM)]
    good_ids = good.groupby("id")["element"].nunique()
    good_ids = good_ids[good_ids == 2].index  # needs both TMAX and TMIN

    picked = stations[stations["id"].isin(good_ids)].copy()
    picked["miles"] = [miles_between(*LUBBOCK, lat, lon) for lat, lon in zip(picked["lat"], picked["lon"])]
    return picked[picked["miles"] <= RADIUS_MILES].sort_values("miles").reset_index(drop=True)


def fetch(url: str, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        urllib.request.urlretrieve(url, out)
    return out


def recent_rows(year: int, ids: set) -> pd.DataFrame:
    """Read a whole-world yearly file in chunks and keep only our stations."""
    url = f"{NOAA}/csv.gz/by_year/{year}.csv.gz"  # these files have no header row
    chunks = pd.read_csv(url, chunksize=2_000_000, dtype=str, header=None, names=COLUMNS)
    parts = [chunk[chunk["ID"].isin(ids)] for chunk in chunks]
    return pd.concat(parts, ignore_index=True)


def copy_to_volume(profile: str) -> None:
    """Upload data/raw/stations.csv, by_station/ and by_year/ to the Databricks Volume."""
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient(profile=profile)
    files = [RAW / "stations.csv", *sorted((RAW / "by_station").glob("*.csv")),
             *sorted((RAW / "by_year").glob("*.csv"))]
    for path in files:
        target = f"{VOLUME}/{path.relative_to(RAW).as_posix()}"
        with open(path, "rb") as f:
            w.files.upload(target, f, overwrite=True)
    print(f"copied {len(files)} files to {VOLUME}")


def main():
    load_dotenv()
    bucket = os.environ["WEATHER_BUCKET"]
    s3 = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("s3")

    stations = read_stations(fetch(f"{NOAA}/ghcnd-stations.txt", RAW / "ghcnd-stations.txt"))
    inventory = read_inventory(fetch(f"{NOAA}/ghcnd-inventory.txt", RAW / "ghcnd-inventory.txt"))
    picked = pick_stations(stations, inventory)
    print(f"{len(picked)} stations within {RADIUS_MILES} miles of Lubbock:")
    print(picked[["id", "name", "state", "miles"]].round(1).to_string(index=False))

    picked.to_csv(RAW / "stations.csv", index=False)
    s3.upload_file(str(RAW / "stations.csv"), bucket, "raw/stations.csv")

    for sid in picked["id"]:
        path = fetch(f"{NOAA}/csv/by_station/{sid}.csv", RAW / "by_station" / f"{sid}.csv")
        s3.upload_file(str(path), bucket, f"raw/by_station/{sid}.csv")
        print(f"uploaded raw/by_station/{sid}.csv")

    ids = set(picked["id"])
    for year in RECENT_YEARS:
        print(f"reading {year} (whole world, filtering to our stations)...", flush=True)
        rows = recent_rows(year, ids)
        out = RAW / "by_year" / f"{year}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out, index=False)
        s3.upload_file(str(out), bucket, f"raw/by_year/{year}.csv")
        print(f"uploaded raw/by_year/{year}.csv ({len(rows)} rows, last date {rows['DATE'].max()})")

    copy_to_volume(os.environ["DATABRICKS_PROFILE"])


if __name__ == "__main__":
    sys.exit(main())
