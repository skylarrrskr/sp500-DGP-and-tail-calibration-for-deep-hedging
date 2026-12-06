# Conditional volatility reconstruction: feasibility report

Status: source inspection and synthetic feasibility only (2026-12-05). No reconstruction was run on the frozen financial simulation collection, no frozen model was used to simulate, and no market path was generated. Exact numerical parity with the original volatility trajectories cannot be claimed, because the original trajectories were never saved. A separate protocol for owner approval is in [PROPOSED_VOLATILITY_RECONSTRUCTION_PROTOCOL.md](PROPOSED_VOLATILITY_RECONSTRUCTION_PROTOCOL.md).

## 1. What was lost and why

The generators computed a daily conditional standard deviation for every simulated return:
- Model A: `sec55_sp500.market.paths` returned `(prices, vol)`.
- Models B/C: `NeuralGenerator.sample_returns` returned `(returns, vols)`.

The V2 recovery writer `dgp_extension/v2/recovery.py::evaluate` kept only the first output (`a,_=...`). For each forecast it saved:
- A: normalized prices `[10000, h+1]`.
- B/C: daily decimal log returns `[10000, h]`.
- Metadata: the day-1 conditional mean, the day-1 conditional standard deviation and the Student-t degrees of freedom `nu`.

No volatility array exists in any of the 4,746 artifacts.

## 2. Model A (GJR-GARCH, Student-t)

**Recursion.** `market.paths` works in percent units. Starting from the origin state `(h0, epsilon0)`:
- `h_k = omega + (alpha + gamma*1[e_{k-1} < 0]) * e_{k-1}^2 + beta*h_{k-1}`
- `e_k = sqrt(h_k) * z_k`, where `z_k` is a standardized Student-t draw (`rng.standard_t(nu, N) * sqrt((nu-2)/nu)`).
- `P_k = P_{k-1} * exp((mu + e_k)/100)`.
- The saved volatility column is `vol[:, k] = sqrt(h_k)/100`.

**Required inputs.**
- The frozen parameters `(mu, omega, alpha, gamma, beta, nu)` from `garch_fit.json`.
- The origin state. `Garch.state_after(val[:i])` filters the observed validation returns through the origin date with `market.observed_path`, starting from the training-end state in `garch_fit.json`. Only approved staged development returns through the forecast origin are needed.
- The saved price paths.

**Recovering innovations.** From saved prices, `e_k = 100*log(P_k/P_{k-1}) - mu`. Feeding these into the recursion gives `h_{k+1}`.

**Timing.** Column 0 is `sqrt(h0)/100`, the filtered standard deviation of the last observed (origin-day) return. Column k ≥ 1 is the standard deviation used for simulated return k. Column 1 equals the artifact's `conditional_std` metadata, which gives a direct check.

**Precision.** The recovered innovations carry exp/log roundoff. In the synthetic test (512 paths × 30 days, synthetic parameters):

| Check | Result |
|---|---|
| Maximum relative σ error | 5.8e-14 |
| Paths that were bitwise identical | 0 % |
| Columns 0 and 1 | Bitwise identical (they depend only on the state) |

A sign flip of a tiny innovation would change `gamma*e^2` by a negligible amount.

## 3. Models B and C (neural Student-t)

**Features.** Each step uses 22 features:
- The last 20 returns.
- The population standard deviation of the last 5 returns.
- The population standard deviation of the last 20 returns.

The features are normalized with the training-only mean and standard deviation in `training.json`, then cast to float32.

**Network.** A float32 MLP (22→32→16→1 for B, →2 for C, tanh activations).
- Standard deviation: `std = 0.01*softplus(raw0)`.
- Mean: for B, the fixed `mu/100` from A; for C, `0.01*raw1`.

**State update.** After each step, the history shifts left and the simulated return is appended (`sample_returns`).

**Required inputs.**
- Frozen weights (the `.weights.h5` file, or the verified NumPy export `weights.npz`).
- `training.json`, which holds the normalizers, `fixed_mean_decimal` and `nu`.
- The 20 observed returns through the origin date.
- The saved simulated returns.

**Why recovery is deterministic.** The saved returns are exactly the float64 values that were fed back into the state, so the recursion is deterministic. In the synthetic test (random weights of the frozen architecture, 512 paths × 30 days, B and C):

| Check | Result |
|---|---|
| Recovered σ, full batch | Bitwise identical to the generator output |
| Recovered σ, two half batches | Also bitwise identical on this machine and BLAS |
| C mean | Recovered bitwise |

The protocol still requires the original batch shape `[10000, 22]`, because batch-shape invariance is a platform property and has not been proven in general.

**Timing.** The existing neural wrapper `NeuralGenerator.sample` puts the standard deviation of return 1 at day 0 and again at day 1. Column k ≥ 1 is the standard deviation of return k. This differs from A only at column 0, where A stores the origin-day standard deviation. The synthetic test confirmed:
- neural column 0 equals column 1;
- GARCH column 0 does not equal column 1.

An A-like origin-day σ for B/C would be `predict(history ending one day before the origin)`, which needs 21 observed returns. The original wrapper did not define this, so the owner must decide it. It must not be filled in silently.

## 4. Verification without saved ground truth

1. **Day-1 check.** The day-1 σ, and for C the day-1 mean, must equal the artifact metadata for every path. All paths share the origin state, so this check is exact for B/C. For A it applies to column 1.
2. **Seeded random-number identity.** Every artifact records `default_rng(SeedSequence([20261129, horizon, origin_index]))`, and draws were taken sequentially, one `standard_t(nu, 10000)` vector per day.
   - Re-drawing the same standardized shocks and comparing them with `(r - mean)/σ`, or with `e/sqrt(h)` for A, independently tests the reconstructed σ.
   - This regenerates random numbers, not market paths. It still re-executes the original sampling stream, so it is listed for owner approval.
   - Synthetic results: maximum gap 4.5e-13 for A and ≤ 1.3e-15 for B/C.
3. **Reporting.** Without saved trajectories, report "consistent with the original random-number identity to tolerance X". Never report exact parity with saved trajectories.

## 5. What reconstruction cannot provide

- It does not provide trailing historical volatility. Historical trailing 20-day volatility is the risk-grouping input and is a different quantity; it is never substituted.
- It does not resolve the day-0 convention or the initial price convention required by the legacy hedging interface ([FAN_COMPATIBILITY_REQUIREMENTS.md](FAN_COMPATIBILITY_REQUIREMENTS.md)).
- Storing reconstructed `[10000, 31]` float64 volatility for every 30-day origin would add roughly the size of the 30-day path store (about 3.3 GB for seven models). On-demand computation from the saved paths avoids duplicating that data.

## 6. Evidence

Synthetic tests: `tests/test_vol_reconstruction_synthetic.py`. They require the research source and are skipped elsewhere. They ran under the canonical isolation guard in the research environment (Python 3.11, NumPy 1.26.4, TensorFlow 2.20.0). Metrics were saved to the private audit directory outside this checkout. Proposed functions: `vol_reconstruction.py`, which is not approved for use on the frozen collection.
