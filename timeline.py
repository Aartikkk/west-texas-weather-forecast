"""Every test-year forecast (2022 on) and the summaries the "time machine" page needs.

Each row is one station on one day: what the LSTM forecast the day before vs the real high.
Reads artifacts/test_forecasts.csv (exported by notebooks/11_export_model.py).
"""

import pandas as pd

HEAT_DAY_F = 95.0      # a real heat-stress day (PRD)
MIN_STATIONS = 20      # a "notable" region-wide day needs at least this many stations reporting


def outcome(hot, flagged):
    """How the heat flag did: caught / missed / false_alarm / none."""
    if hot and flagged:
        return "caught"
    if hot:
        return "missed"
    if flagged:
        return "false_alarm"
    return "none"


def load(path, heat_line_f):
    df = pd.read_csv(path)
    df["miss_f"] = (df["forecast_high"] - df["actual_high"]).round(1)
    df["hot"] = df["actual_high"] >= HEAT_DAY_F
    df["flagged"] = df["forecast_high"] >= heat_line_f
    df["outcome"] = [outcome(h, f) for h, f in zip(df["hot"], df["flagged"])]
    return df.sort_values(["forecast_for", "station_id"]).reset_index(drop=True)


def daily_summary(df):
    """One row per day across all stations: how many reported, average real high and miss, heat days."""
    g = df.assign(abs_miss=df["miss_f"].abs(), caught=df["outcome"] == "caught").groupby("forecast_for")
    out = pd.DataFrame({
        "reporting": g.size(),
        "mean_high_f": g["actual_high"].mean().round(1),
        "mean_abs_miss_f": g["abs_miss"].mean().round(2),
        "heat_days": g["hot"].sum().astype(int),
        "caught": g["caught"].sum().astype(int),
    }).reset_index().rename(columns={"forecast_for": "date"})
    return out


def longest_heat_wave(days):
    """Longest run of back-to-back days where at least half of the reporting stations hit 95 °F."""
    best, run = None, None
    prev = None
    for r in days.itertuples(index=False):
        hot_day = r.reporting >= MIN_STATIONS and r.heat_days * 2 >= r.reporting
        consecutive = prev is not None and (pd.Timestamp(r.date) - pd.Timestamp(prev)).days == 1
        if hot_day:
            run = {"start": r.date, "end": r.date, "length": 1} if not (run and consecutive) else \
                {**run, "end": r.date, "length": run["length"] + 1}
            if best is None or run["length"] > best["length"]:
                best = run
        else:
            run = None
        prev = r.date
    return best


def notable_days(days):
    """A few days worth jumping to, each with a short title and detail line."""
    big = days[days["reporting"] >= MIN_STATIONS]
    if big.empty:
        return []
    out = []

    def add(row, title, detail):
        out.append({"date": row["date"], "title": title, "detail": detail})

    hottest = big.loc[big["mean_high_f"].idxmax()]
    add(hottest, "Hottest day", f"Region averaged {hottest['mean_high_f']:.0f} °F")
    wave = longest_heat_wave(big)
    if wave and wave["length"] >= 2:
        out.append({"date": wave["start"], "title": "Longest heat wave",
                    "detail": f"{wave['length']} days in a row with most stations at 95 °F+"})
    worst = big.loc[big["mean_abs_miss_f"].idxmax()]
    add(worst, "Worst forecast day", f"Off by {worst['mean_abs_miss_f']:.1f} °F on average")
    best = big.loc[big["mean_abs_miss_f"].idxmin()]
    add(best, "Best forecast day", f"Off by {best['mean_abs_miss_f']:.1f} °F on average")
    coldest = big.loc[big["mean_high_f"].idxmin()]
    add(coldest, "Coldest day", f"Region averaged {coldest['mean_high_f']:.0f} °F")
    return out


def day_rows(df, date):
    """All stations on one day."""
    part = df[df["forecast_for"] == date]
    return [{"station_id": r.station_id, "forecast_high_f": round(float(r.forecast_high), 1),
             "actual_high_f": round(float(r.actual_high), 1), "miss_f": float(r.miss_f), "outcome": r.outcome}
            for r in part.itertuples(index=False)]


def compact(df):
    """Every forecast, small enough for the web page to load once: day number from the first date,
    forecast and real high per station."""
    start = pd.Timestamp(df["forecast_for"].min())
    offsets = (pd.to_datetime(df["forecast_for"]) - start).dt.days
    out = {}
    for sid, idx in df.groupby("station_id").groups.items():
        out[sid] = [[int(offsets[i]), round(float(df.at[i, "forecast_high"]), 1), round(float(df.at[i, "actual_high"]), 1)]
                    for i in idx]
    return {"start": str(start.date()), "stations": out}
