"""Turn a raw NOAA station file into one row per day: date, high, low, rain."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def tenths_c_to_f(value):
    """NOAA stores temperature in tenths of a degree Celsius (215 = 21.5 C)."""
    return value / 10 * 9 / 5 + 32


def tenths_mm_to_inches(value):
    """NOAA stores rain in tenths of a millimetre."""
    return value / 10 / 25.4


def to_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per day with high_f, low_f and rain_in."""
    rows = raw[raw["ELEMENT"].isin(["TMAX", "TMIN", "PRCP"])]
    rows = rows[rows["Q_FLAG"].isna()]  # drop values that failed NOAA quality checks
    daily = rows.pivot_table(index="DATE", columns="ELEMENT", values="DATA_VALUE", aggfunc="first")
    out = pd.DataFrame({
        "date": pd.to_datetime(daily.index.astype(str), format="%Y%m%d"),
        "high_f": tenths_c_to_f(daily["TMAX"]).round(1).values,
        "low_f": tenths_c_to_f(daily["TMIN"]).round(1).values,
        "rain_in": tenths_mm_to_inches(daily["PRCP"]).round(2).values,
    })
    return out.sort_values("date").reset_index(drop=True)


def chart(daily: pd.DataFrame, out: Path, years: int = 5) -> None:
    recent = daily[daily["date"] >= daily["date"].max() - pd.DateOffset(years=years)]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(recent["date"], recent["high_f"], lw=0.6, color="#c0504d", label="Daily high")
    ax.plot(recent["date"], recent["low_f"], lw=0.6, color="#4f81bd", label="Daily low")
    ax.axhline(95, color="gray", ls="--", lw=0.8, label="95°F heat-stress line")
    ax.set_title(f"Lubbock airport, last {years} years")
    ax.set_ylabel("°F")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    station = sys.argv[1] if len(sys.argv) > 1 else "USW00023042"
    raw = pd.read_csv(f"data/raw/{station}.csv", low_memory=False)
    daily = to_daily(raw)
    Path("data/clean").mkdir(parents=True, exist_ok=True)
    daily.to_csv(f"data/clean/{station}_daily.csv", index=False)
    chart(daily, Path("chart.png"))
    print(f"{len(daily)} days, {daily['date'].min().date()} to {daily['date'].max().date()}")
    print(daily.tail())
