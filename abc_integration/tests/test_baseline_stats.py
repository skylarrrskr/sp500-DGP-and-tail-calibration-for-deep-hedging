"""Synthetic tests of baseline predictive statistics and the ex-post ECDF convention. NumPy only."""
import numpy as np
import pytest

from abc_integration.baseline_stats import QUANTILE_LEVELS, QUANTILE_NAMES, ecdf_at_realized, predictive_statistics


def test_statistics_match_numpy_definitions_and_keep_extremes():
    rng = np.random.default_rng(5)
    x = rng.standard_t(3, size=(4, 10000)) * 0.05
    x[0, 0] = 25.0; x[1, 1] = -30.0   # extremes must be reflected, never removed
    s = predictive_statistics(x)
    assert s['sim_max'][0] == 25.0 and s['sim_min'][1] == -30.0 and np.all(s['n_paths'] == 10000)
    assert np.array_equal(s['sim_std_ddof0'], x.std(axis=1)) and np.array_equal(s['sim_median'], np.median(x, axis=1))
    for p, name in zip(QUANTILE_LEVELS, QUANTILE_NAMES):
        assert np.array_equal(s[name], np.quantile(x, p, axis=1, method='linear'))
        assert np.array_equal(s[name][2], np.quantile(x[2], p))   # row-wise equals whole-matrix computation
    assert QUANTILE_NAMES == ('q01', 'q05', 'q10', 'q25', 'q50', 'q75', 'q90', 'q95', 'q99')
    assert np.array_equal(s['q50'], s['sim_median'])


def test_ecdf_tie_convention_and_validation():
    x = np.array([[0.0, 1.0, 1.0, 2.0], [5.0, 6.0, 7.0, 8.0]])
    le, lt = ecdf_at_realized(x, np.array([1.0, 4.0]))
    assert list(le) == [0.75, 0.0] and list(lt) == [0.25, 0.0]
    with pytest.raises(ValueError):
        predictive_statistics(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        ecdf_at_realized(x, np.array([1.0]))
