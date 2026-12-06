"""Synthetic feasibility of conditional-volatility reconstruction (research source required).

Uses only synthetic parameters, synthetic histories and random synthetic network weights. No
frozen model, saved artifact or market data is used, and nothing is written except optional
metrics to a caller-supplied new file (ABCS_FEASIBILITY_METRICS).
"""
import json
import os

import numpy as np
import pytest

from abc_integration.vol_reconstruction import (garch_sigma_from_prices, neural_sigma_from_returns,
                                                neural_wrapper_layout, standardized_residuals)

market = pytest.importorskip('sec55_sp500.market')
model = pytest.importorskip('dgp_extension.neural.model')
METRICS = {}

PARAMS = np.array([0.04, 0.05, 0.02, 0.35, 0.72, 8.0])   # synthetic GJR-GARCH, percent units
STATE = {'h0': 1.3, 'epsilon0': -0.9}


def _seed(k):
    return np.random.default_rng(np.random.SeedSequence([987654, 30, k]))


def _redraw(seed_index, nu, n, h):
    rng = _seed(seed_index)
    return np.column_stack([rng.standard_t(nu, n) for _ in range(h)])


def test_garch_sigma_recovered_from_saved_prices():
    n, h = 512, 30
    prices, vol = market.paths(PARAMS, STATE, 100.0, n, _seed(1), days=h)
    sigma, innovation = garch_sigma_from_prices(prices, PARAMS, STATE)
    assert np.array_equal(sigma[:, 0], vol[:, 0]) and np.array_equal(sigma[:, 1], vol[:, 1])
    rel = float(np.max(np.abs(sigma / vol - 1)))
    z = standardized_residuals(innovation, 0.0, 100 * sigma[:, 1:], PARAMS[-1])
    zgap = float(np.max(np.abs(z - _redraw(1, PARAMS[-1], n, h))))
    METRICS['garch'] = {'paths': n, 'days': h, 'max_rel_sigma_diff': rel, 'bitwise_equal_paths_fraction': float(np.mean(np.all(sigma == vol, axis=1))),
                        'max_abs_redraw_residual_gap': zgap}
    assert rel < 1e-10 and zgap < 1e-8


def _generator(kind):
    rng = np.random.default_rng(11 if kind == 'B' else 12); out = 1 if kind == 'B' else 2
    w = [(rng.standard_normal(s) * 0.3).astype(np.float32) for s in [(22, 32), (32,), (32, 16), (16,), (16, out), (out,)]]
    hist = rng.standard_t(5, size=(400, 20)) * 0.01
    x = np.column_stack((hist, np.std(hist[:, -5:], axis=1), np.std(hist, axis=1)))
    return model.NeuralGenerator(kind, w, x.mean(axis=0), x.std(axis=0), 0.0004, 9.0), rng.standard_t(5, 20) * 0.01


@pytest.mark.parametrize('kind', ['B', 'C'])
def test_neural_sigma_recovered_bitwise_from_saved_returns(kind):
    gen, observed = _generator(kind); n, h = 512, 30
    returns, vols = gen.sample_returns(observed, h, n, _seed(2))
    mean, sigma = neural_sigma_from_returns(gen.predict, observed, returns)
    assert np.array_equal(sigma, vols)
    z = standardized_residuals(returns, mean, sigma, gen.nu)
    zgap = float(np.max(np.abs(z - _redraw(2, gen.nu, n, h))))
    half = np.vstack([neural_sigma_from_returns(gen.predict, observed, returns[:256])[1],
                      neural_sigma_from_returns(gen.predict, observed, returns[256:])[1]])
    METRICS[f'neural_{kind}'] = {'paths': n, 'days': h, 'sigma_bitwise_equal_full_batch': True, 'max_abs_redraw_residual_gap': zgap,
                                 'split_batch_bitwise_equal': bool(np.array_equal(half, vols)),
                                 'split_batch_max_rel_diff': float(np.max(np.abs(half / vols - 1)))}
    assert zgap < 1e-8
    np.testing.assert_allclose(half, vols, rtol=1e-6, atol=0)


def test_neural_wrapper_day_zero_convention_differs_from_garch():
    gen, observed = _generator('B')
    prices, vol = gen.sample(observed, 5, 64, _seed(3))
    assert np.array_equal(vol[:, 0], vol[:, 1])
    returns = np.diff(np.log(prices), axis=1)
    _, sigma = neural_sigma_from_returns(gen.predict, observed, returns)
    layout = neural_wrapper_layout(sigma)
    np.testing.assert_allclose(layout, vol, rtol=1e-5, atol=0)   # prices round-trip adds roundoff; float32 network
    gp, gv = market.paths(PARAMS, STATE, 100.0, 64, _seed(4), days=5)
    assert not np.array_equal(gv[:, 0], gv[:, 1])   # A: day 0 is the origin-day sigma
    METRICS['conventions'] = {'neural_col0_equals_col1': True, 'garch_col0_equals_col1': False,
                              'neural_sigma_from_price_roundtrip_max_rel': float(np.max(np.abs(layout / vol - 1)))}


def teardown_module(module):
    path = os.environ.get('ABCS_FEASIBILITY_METRICS')
    if path and METRICS:
        with open(path, 'x', encoding='utf-8') as f:
            json.dump(METRICS, f, indent=2); f.write('\n')
