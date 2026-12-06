"""Synthetic-only tests of NumPy-only B/C inference; parity test runs only where research source exists."""
import hashlib
import json

import numpy as np
import pytest

from abc_integration.portable_neural import PortableNeuralGenerator, WEIGHT_KEYS, check_reference, load_portable_neural


def _synthetic(kind, seed=7):
    rng = np.random.default_rng(seed); out = 1 if kind == 'B' else 2
    shapes = [(22, 32), (32,), (32, 16), (16,), (16, out), (out,)]
    w = [(rng.standard_normal(s) * 0.3).astype(np.float32) for s in shapes]
    hist = rng.standard_t(5, size=(300, 20)) * 0.01
    x = np.column_stack((hist, np.std(hist[:, -5:], axis=1), np.std(hist, axis=1)))
    return w, x.mean(axis=0), x.std(axis=0), hist


def _stage(tmp_path, kind):
    w, m, s, hist = _synthetic(kind)
    d = tmp_path / kind; d.mkdir()
    np.savez(d / 'weights.npz', **dict(zip(WEIGHT_KEYS, w)))
    (d / 'training.json').write_text(json.dumps({'kind': kind, 'seed': 101, 'feature_mean': m.tolist(), 'feature_std': s.tolist(),
                                                 'fixed_mean_decimal': 0.0004, 'nu': 11.0}), encoding='utf-8')
    return d, hashlib.sha256((d / 'weights.npz').read_bytes()).hexdigest(), w, m, s, hist


@pytest.mark.parametrize('kind', ['B', 'C'])
def test_portable_load_predict_and_reference(tmp_path, kind):
    d, digest, w, m, s, hist = _stage(tmp_path, kind)
    g = load_portable_neural(d, expected_weights_sha256=digest, expected_kind=kind, expected_seed=101)
    mean, std = g.predict(hist)
    assert mean.shape == std.shape == (300,) and np.all(std > 0)
    if kind == 'B':
        assert np.all(mean == 0.0004)
    np.savez(d / 'ref.npz', histories=hist, mean=mean, std=std)
    assert check_reference(g, d / 'ref.npz')['bitwise_equal']
    with pytest.raises(ValueError):
        load_portable_neural(d, expected_weights_sha256='0' * 64)
    with pytest.raises(ValueError):
        load_portable_neural(d, expected_weights_sha256=digest, expected_kind='C' if kind == 'B' else 'B')


@pytest.mark.parametrize('kind', ['B', 'C'])
def test_bitwise_parity_with_research_generator(kind):
    model = pytest.importorskip('dgp_extension.neural.model')
    w, m, s, hist = _synthetic(kind)
    original = model.NeuralGenerator(kind, w, m, s, 0.0004, 11.0)
    portable = PortableNeuralGenerator(kind, w, m, s, 0.0004, 11.0)
    for a, b in zip(original.predict(hist), portable.predict(hist)):
        assert np.array_equal(a, b)
