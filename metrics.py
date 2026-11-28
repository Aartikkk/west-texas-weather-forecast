"""How every forecast model is scored (all temperatures in °F).

- MAE: on average, how many degrees off the forecast is
- RMSE: like MAE, but big misses count more
- heat_recall: share of real heat-stress days (high >= heat_f) the forecast flagged
- heat_precision: share of heat-stress flags that were right

`flag_f` is the forecast value that raises a heat-stress flag. It defaults to the heat line
itself (95 °F) but can be set lower for a model that leans toward "normal" weather.
"""
import numpy as np

HEAT_F = 95.0


def scores(actual, forecast, heat_f=HEAT_F, flag_f=None):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape or actual.size == 0:
        raise ValueError("actual and forecast must be the same non-empty length")
    flag_f = heat_f if flag_f is None else flag_f

    err = forecast - actual
    hot_real = actual >= heat_f
    flagged = forecast >= flag_f
    hits = int((hot_real & flagged).sum())
    return {
        "mae_f": round(float(np.abs(err).mean()), 2),
        "rmse_f": round(float(np.sqrt((err ** 2).mean())), 2),
        "heat_recall": round(hits / hot_real.sum(), 3) if hot_real.any() else None,
        "heat_precision": round(hits / flagged.sum(), 3) if flagged.any() else None,
    }


def improvement_pct(baseline_mae, model_mae):
    """How much lower the model's MAE is than the baseline's, in percent."""
    return round((baseline_mae - model_mae) / baseline_mae * 100, 1)
