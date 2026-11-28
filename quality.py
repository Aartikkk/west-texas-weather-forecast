"""Rules for impossible weather values.

The same limits are used in the Databricks Gold notebook (04_gold) and checked
by 05_quality_checks. Keep the numbers here and in 04_gold in sync.
"""

TEMP_MIN_F = -30.0   # colder than any West Texas record
TEMP_MAX_F = 125.0   # hotter than the Texas record (120 F)
RAIN_MAX_IN = 15.0   # far above the wettest day on record near Lubbock


def problems(high_f, low_f, rain_in):
    """List what is wrong with one day's values. Missing values (None) are not problems."""
    found = []
    for name, value in (("high", high_f), ("low", low_f)):
        if value is not None and not TEMP_MIN_F <= value <= TEMP_MAX_F:
            found.append(f"{name} out of range")
    if high_f is not None and low_f is not None and high_f < low_f:
        found.append("high below low")
    if rain_in is not None and not 0 <= rain_in <= RAIN_MAX_IN:
        found.append("rain out of range")
    return found
