"""Download the daily weather file for one NOAA station into data/raw/."""
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"
LUBBOCK_AIRPORT = "USW00023042"


def download(station_id: str = LUBBOCK_AIRPORT) -> Path:
    out = Path("data/raw") / f"{station_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(BASE_URL.format(station_id), out)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    download(*sys.argv[1:])
