"""PROPOSED conditional-volatility reconstruction functions — synthetic feasibility only.

Status: not approved for use on the frozen financial simulation collection. These functions were
tested only on synthetic generator output (see tests/test_vol_reconstruction_synthetic.py). Formal
reconstruction requires owner approval of docs/PROPOSED_VOLATILITY_RECONSTRUCTION_PROTOCOL.md.

Timing conventions (do not silently equate them):

* Model A (``sec55_sp500.market.paths``): column 0 is sqrt(h0)/100, the filtered conditional
  standard deviation of the *last observed* return (the origin-day return); column k >= 1 is the
  conditional standard deviation used to draw return k.
* Neural wrapper (``NeuralGenerator.sample``): column 0 repeats the next-return standard
  deviation (that of return 1), and column k >= 1 is the standard deviation used for return k.

For k >= 1 both conventions mean "conditional std of the return ending on day k". They differ only
at column 0. Historical trailing 20-day volatility is a different quantity and is never used here.
"""
import numpy as np

GARCH_CONVENTION = 'A: col0 = sigma of last observed (origin-day) return; col k = sigma of simulated return k'
NEURAL_WRAPPER_CONVENTION = 'neural wrapper: col0 = col1 = sigma of simulated return 1; col k = sigma of return k'


def garch_sigma_from_prices(prices, params, state):
    """Recover A's daily sigma [N, h+1] and percent innovations [N, h] from saved prices.

    Mirrors the recursion in ``market.paths``: P[k] = P[k-1]*exp((mu + e_k)/100),
    h_k = omega + (alpha + gamma*1[e_{k-1}<0]) * e_{k-1}^2 + beta*h_{k-1}, e_k = sqrt(h_k)*z_k,
    starting from the origin state (h0, epsilon0). Innovations are recovered as
    100*log(P[k]/P[k-1]) - mu, so they carry floating-point roundoff relative to the originals.
    """
    mu, omega, alpha, gamma, beta, _nu = [float(x) for x in params]
    p = np.asarray(prices, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Positive finite prices [N, h+1] required')
    innovation = 100.0 * np.diff(np.log(p), axis=1) - mu
    n, m = p.shape
    variance = np.full(n, float(state['h0']))
    previous = np.full(n, float(state['epsilon0']))
    sigma = np.empty((n, m))
    sigma[:, 0] = np.sqrt(variance) / 100
    for k in range(1, m):
        variance = omega + (alpha + gamma * (previous < 0)) * previous ** 2 + beta * variance
        sigma[:, k] = np.sqrt(variance) / 100
        previous = innovation[:, k - 1]
    return sigma, innovation


def neural_sigma_from_returns(predict, observed_history, simulated_returns):
    """Recompute B/C conditional mean and sigma [N, h] for each saved simulated return.

    ``predict`` is the frozen generator's one-step function; ``observed_history`` holds at least
    the 20 observed returns through the origin date; ``simulated_returns`` are the saved daily
    returns. Each step feeds the saved return back into the 20-return state exactly as the
    original sampler did. The batch shape equals the original [N, 22] feature batch.
    """
    r = np.asarray(simulated_returns, dtype=np.float64)
    obs = np.asarray(observed_history, dtype=np.float64)[-20:]
    if r.ndim != 2 or obs.shape != (20,) or not np.isfinite(r).all() or not np.isfinite(obs).all():
        raise ValueError('Need [N, h] finite returns and 20 finite observed returns')
    n, h = r.shape
    history = np.tile(obs, (n, 1))
    mean = np.empty((n, h)); sigma = np.empty((n, h))
    for k in range(h):
        mean[:, k], sigma[:, k] = predict(history)
        history[:, :-1] = history[:, 1:]; history[:, -1] = r[:, k]
    return mean, sigma


def neural_wrapper_layout(sigma):
    """[N, h] -> [N, h+1] using the existing neural wrapper's day-0 convention (repeat return 1)."""
    s = np.asarray(sigma, dtype=np.float64)
    return np.column_stack((s[:, 0], s))


def standardized_residuals(returns, mean, sigma, nu):
    """(r - mean)/sigma rescaled to raw Student-t units for comparison with seeded RNG draws."""
    return (np.asarray(returns) - mean) / sigma / np.sqrt((nu - 2) / nu)
