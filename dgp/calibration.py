"""Calibrate return forecasts by volatility group."""

from dataclasses import dataclass

import numpy as np


METHODS = ("original", "global", "by_volatility")
DEFAULT_SCALES = (1.0, 0.8, 1.2, 1.5)


@dataclass(frozen=True)
class Calibration:
    cutoff: float
    global_scale: float
    ordinary_scale: float
    high_scale: float
    level: float = 0.05


def _forecast_inputs(simulated, volatility):
    simulated = np.asarray(simulated, dtype=float)
    volatility = np.asarray(volatility, dtype=float)
    if (
        simulated.ndim != 2
        or simulated.shape[0] == 0
        or simulated.shape[1] < 2
        or volatility.shape != (simulated.shape[0],)
    ):
        raise ValueError("Provide simulated returns [origin, path] and volatility [origin].")
    if not np.isfinite(simulated).all() or not np.isfinite(volatility).all():
        raise ValueError("Simulated returns and volatility must be finite.")
    if np.any(volatility < 0):
        raise ValueError("Volatility must be nonnegative.")
    return simulated, volatility


def _realized_matrix(realized, n_origins):
    realized = np.asarray(realized, dtype=float)
    if realized.ndim == 1:
        realized = realized[:, None]
    if realized.ndim != 2 or realized.shape[0] != n_origins or realized.shape[1] == 0:
        raise ValueError("Provide one or more realized returns per forecast origin.")
    if not np.isfinite(realized).all():
        raise ValueError("Realized returns must be finite.")
    return realized


def quantile_scores(predicted, realized, level=0.05):
    """Get the mean pinball loss for each forecast and method."""
    predicted = np.asarray(predicted, dtype=float)
    if predicted.ndim != 2 or not np.isfinite(predicted).all():
        raise ValueError("Provide finite predicted quantiles [origin, method].")
    if not 0 < level < 1:
        raise ValueError("Quantile level must be between zero and one.")
    realized = _realized_matrix(realized, len(predicted))
    errors = realized[:, :, None] - predicted[:, None, :]
    scores = np.maximum(level * errors, (level - 1) * errors)
    return scores.mean(axis=1)


def fit_calibration(
    simulated, realized, volatility, *, cutoff=None, level=0.05, scales=DEFAULT_SCALES
):
    """Fit scales on the development set."""
    simulated, volatility = _forecast_inputs(simulated, volatility)
    candidates = np.asarray(scales, dtype=float)
    if candidates.ndim != 1 or candidates.size == 0 or not np.all(
        np.isfinite(candidates) & (candidates > 0)
    ):
        raise ValueError("Candidate scales must be finite and strictly positive.")
    if cutoff is None:
        cutoff = float(np.quantile(volatility, 0.75))
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("The volatility cutoff must be finite and nonnegative.")
    high_vol = volatility > cutoff
    if not high_vol.any() or high_vol.all():
        raise ValueError("Development data must include ordinary and high volatility.")

    center = simulated.mean(axis=1, keepdims=True)
    raw_quantile = np.quantile(simulated, level, axis=1)[:, None]
    candidate_quantiles = center + (raw_quantile - center) * candidates
    scores = quantile_scores(candidate_quantiles, realized, level)

    return Calibration(
        cutoff=float(cutoff),
        global_scale=float(candidates[scores.mean(axis=0).argmin()]),
        ordinary_scale=float(candidates[scores[~high_vol].mean(axis=0).argmin()]),
        high_scale=float(candidates[scores[high_vol].mean(axis=0).argmin()]),
        level=level,
    )


def predict_quantiles(simulated, volatility, fit):
    """Get the quantile forecast for each method."""
    simulated, volatility = _forecast_inputs(simulated, volatility)
    high_vol = volatility > fit.cutoff
    group_scale = np.where(high_vol, fit.high_scale, fit.ordinary_scale)
    center = simulated.mean(axis=1)
    raw = np.quantile(simulated, fit.level, axis=1)
    global_q = center + fit.global_scale * (raw - center)
    grouped_q = center + group_scale * (raw - center)
    return np.column_stack((raw, global_q, grouped_q))


def summarize(forecasts, realized, volatility, fit):
    """Report scores and breaches for each volatility group."""
    simulated, volatility = _forecast_inputs(forecasts, volatility)
    predicted = predict_quantiles(simulated, volatility, fit)
    realized = _realized_matrix(realized, len(predicted))
    scores = quantile_scores(predicted, realized, fit.level)
    breaches = realized[:, :, None] < predicted[:, None, :]
    high_vol = volatility > fit.cutoff
    rows = []

    for name, mask in (("ordinary", ~high_vol), ("high", high_vol)):
        if not mask.any():
            continue
        for index, method in enumerate(METHODS):
            rows.append(
                {
                    "group": name,
                    "method": method,
                    "origins": int(mask.sum()),
                    "pinball": float(scores[mask, index].mean()),
                    "breaches": int(breaches[mask, :, index].sum()),
                    "outcomes": int(realized[mask].size),
                }
            )
    return rows
