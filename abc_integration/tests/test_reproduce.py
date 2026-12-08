"""Synthetic tests of the S3/S4 weight-reproduction code (NumPy + pytest only)."""
import numpy as np
import pytest

from abc_integration.reproduce import energy, s3_weights, s4_qp, windows


def test_history_windows():
    assert windows.history_window(23, 5) == ()
    assert windows.history_window(24, 5) == tuple(range(0, 20))
    assert windows.history_window(49, 30) == tuple(range(0, 20))
    assert windows.history_window(100, 30) == tuple(range(51, 71))
    dates = [f'd{k:03d}' for k in range(300)]
    assert windows.check_completion(100, 30, windows.history_window(100, 30), dates, [dates[i + 30] for i in range(260)])
    with pytest.raises(ValueError):
        windows.check_completion(60, 30, (31,), dates, [dates[i + 30] for i in range(260)])


def test_inverse_score_weights():
    assert np.allclose(s3_weights.inverse_score_weights([1.0, 2.0, 4.0]), [4 / 7, 2 / 7, 1 / 7], rtol=0, atol=1e-15)
    assert np.array_equal(s3_weights.inverse_score_weights([0.0, 1.0, 0.0]), [0.5, 0.0, 0.5])
    scores = {i: np.array([1.0 + i, 2.0, 3.0]) for i in range(40)}
    assert np.allclose(s3_weights.rolling_mean_scores(scores, 24), [1.0 + 9.5, 2.0, 3.0])


def _samples(seed, n=300):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, s, size=(n, 6)) + m for s, m in ((1.0, 0.0), (1.4, 0.1), (0.8, -0.1))]


def test_energy_components_match_bruteforce_and_mixture():
    xs, y = _samples(1, 60), np.zeros(6)
    a, D = energy.components(xs, y)
    for j in range(3):
        assert abs(a[j] - np.mean(np.linalg.norm(xs[j] - y, axis=1))) < 1e-12
        for k in range(3):
            brute = np.mean(np.linalg.norm(xs[j][:, None] - xs[k][None], axis=2))
            assert abs(D[j, k] - brute) < 1e-12
    w = np.array([1, 2, 3]) / 6
    pool = np.vstack([np.repeat(xs[j], m, axis=0) for j, m in enumerate((1, 2, 3))])
    es = np.mean(np.linalg.norm(pool - y, axis=1)) - 0.5 * np.mean(np.linalg.norm(pool[:, None] - pool[None], axis=2))
    assert abs(energy.mixture_energy(a, D, w) - es) < 1e-12
    assert energy.cumulative_grid(np.ones((2, 30))).tolist() == [[5, 10, 15, 20, 25, 30]] * 2


@pytest.mark.parametrize('seed', [1, 2, 3, 4])
def test_simplex_minimum_beats_dense_grid(seed):
    xs = _samples(seed)
    y = np.full(6, 0.3 * (seed - 2))
    a, D = energy.components(xs, y)
    D = 0.5 * (D + D.T)
    w, rec = s4_qp.solve(a, D)
    assert rec['kkt_pass'] and abs(w.sum() - 1) < 1e-14 and (w >= 0).all()
    g = np.array([(i, j, 200 - i - j) for i in range(201) for j in range(201 - i)]) / 200
    grid = g @ a - 0.5 * np.einsum('ij,jk,ik->i', g, D, g)
    assert rec['objective'] <= grid.min() + 1e-13 * abs(a).max()


def test_vertex_solution_when_one_candidate_dominates():
    a = np.array([1.0, 2.0, 2.0])
    D = np.array([[0.2, 1.0, 1.0], [1.0, 0.2, 1.0], [1.0, 1.0, 0.2]])
    w, rec = s4_qp.solve(a, D)
    assert np.array_equal(w, [1.0, 0.0, 0.0]) and rec['support'] == 'A' and rec['kkt_pass']
