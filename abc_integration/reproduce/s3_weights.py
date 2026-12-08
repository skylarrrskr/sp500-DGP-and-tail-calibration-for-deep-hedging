"""S3 inverse historical five-day Energy Score weights (frozen rule).

L_m = mean of the 20 completed five-day Energy Scores of candidate m (A, B, C) over the causal window;
w_m is proportional to min(L)/L_m. If any L_m is exactly 0, the weight is shared equally among the zero-score
candidates. Weights are validated to be finite, nonnegative and to sum to one within 1e-14.
"""
import numpy as np

from .windows import S3_HORIZON, history_window


def inverse_score_weights(mean_scores):
    s = np.asarray(mean_scores, dtype=np.float64)
    if s.shape != (3,) or not np.isfinite(s).all() or (s < 0).any():
        raise ValueError('Expected three finite nonnegative scores')
    zeros = s == 0
    ratios = zeros.astype(float) if zeros.any() else s.min() / s
    w = ratios / ratios.sum()
    if not np.isfinite(w).all() or (w < 0).any() or abs(np.sum(w) - 1) > 1e-14:
        raise ValueError('Invalid normalized weights')
    return w


def rolling_mean_scores(scores, t, h=S3_HORIZON):
    """scores: mapping origin -> length-3 array (A, B, C) of five-day Energy Scores; returns the window mean."""
    origins = history_window(t, h)
    if not origins:
        raise ValueError('Warm-up: fewer than 20 completed forecasts')
    x = np.array([np.asarray(scores[i], dtype=np.float64) for i in origins])
    return x.mean(axis=0)


def s3_weights(scores, t):
    return inverse_score_weights(rolling_mean_scores(scores, t))
