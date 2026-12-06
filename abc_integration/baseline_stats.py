"""Baseline (pre-calibration) statistics of saved predictive distributions. NumPy only.

All statistics are computed in float64 on the exported [origin, path] cumulative log returns.
Quantiles use ``numpy.quantile(..., method='linear')`` (Hyndman-Fan type 7, NumPy's default):
for sorted x[0..n-1] and level p, position (n-1)*p with linear interpolation between neighbours.
The empirical CDF at the realized target is EX-POST evaluation information (Category C).
"""
import numpy as np

QUANTILE_LEVELS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
QUANTILE_NAMES = tuple(f'q{int(round(p * 100)):02d}' for p in QUANTILE_LEVELS)
QUANTILE_METHOD = 'linear'


def predictive_statistics(simulated):
    """Category B: per-origin mean, median, population std, min, max and quantiles."""
    x = np.asarray(simulated, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError('Finite simulated returns [origin, path] required')
    q = np.quantile(x, QUANTILE_LEVELS, axis=1, method=QUANTILE_METHOD)
    out = {'sim_mean': x.mean(axis=1), 'sim_median': np.median(x, axis=1), 'sim_std_ddof0': x.std(axis=1),
           'sim_min': x.min(axis=1), 'sim_max': x.max(axis=1)}
    out.update({name: q[k] for k, name in enumerate(QUANTILE_NAMES)})
    out['n_paths'] = np.full(len(x), x.shape[1], dtype=np.int64)
    return out


def ecdf_at_realized(simulated, realized):
    """Category C (ex post): fraction of paths <= realized, and fraction strictly < realized.

    Ties are rare for continuous draws; reporting both bounds makes the tie convention explicit.
    """
    x = np.asarray(simulated, dtype=np.float64); y = np.asarray(realized, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),):
        raise ValueError('simulated [origin, path] and realized [origin] required')
    return (x <= y[:, None]).mean(axis=1), (x < y[:, None]).mean(axis=1)
