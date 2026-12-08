# Final six-mechanism market-generator delivery (2026-12-08)

This is code documentation only. The data are delivered separately to named teammates; **no data, model weights, paths or outcomes are in this repository.**

## Mechanisms and instances

- A: shared GJR-GARCH (Student-t).
- B: neural conditional volatility, learning rate 0.0005.
- C: neural conditional mean and volatility, learning rate 0.001.
- S3-Dynamic: inverse historical five-day Energy Score weights.
- S4-5-Dynamic: direct simplex minimization of the historical five-day daily-vector Energy Score.
- S4-30-Dynamic: direct simplex minimization of the historical thirty-day cumulative-grid Energy Score.

Every mechanism except A has matched groups 101/202/303. Group s mixes A, B_s and C_s. In total there are 16 instances. B and C use the official strict-batch-128 checkpoints.

**Sample.** The frozen thirty-day common sample has 159 development-validation origins (2016-03-11 → 2016-10-25), each with 10,000 complete paths. It gives 1,113 base origin-instance records and 1,431 mixture records. This is exploratory development evidence, not an independent test.

The delivery is **not** the full research candidate collection. The Equal mixture, original S, PathHard, fixed controls and Oracle methods stay in the research archive.

## Code

| Module | Role | Needed for ordinary use |
|---|---|---|
| `final_generators.py` | `FinalDelivery(root)`: calibration arrays, origin-known information, ex-post outcomes, complete daily paths, prices with an explicit P0, and row provenance. Every file is checked by SHA-256 against the delivery manifest. | yes |
| `package_docs/final_delivery/` | README, data dictionary, `example_leyan.py`, `example_fan.py` (copied into the data delivery) | yes |
| `reproduce/windows.py` | Causal 20-completed-forecast history: i = t−h−19 … t−h | no |
| `reproduce/s3_weights.py` | w ∝ min(L)/L, with L the mean of 20 completed five-day Energy Scores | no |
| `reproduce/energy.py` | Exact decomposition ES(w) = a′w − ½w′Dw; five-day vector and cumulative grid (days 5, 10, …, 30) | no |
| `reproduce/s4_qp.py` | Exact simplex minimization by face enumeration, with KKT checks | no |

Ordinary loading never optimizes, samples or reads historical outcomes beyond the delivered arrays. Mixture paths are rebuilt from frozen ordered row maps over the original base archives; no new random permutation is ever drawn.

## Conventions

- **Units:** decimal log returns. No clipping or winsorizing.
- **Terminal returns:** A uses log(P30/P0) of the saved prices; B/C use the sum of saved daily returns; a mixture uses the terminal of each selected source row.
- **Prices:** A uses the saved P0 = 100 archive rescaled to the chosen P0; B/C use P0·exp(cumsum).
- **`historical_volatility_20d`:** ddof = 0 standard deviation of the 20 observed daily returns ending on the origin date. It is origin-known and not annualized.
- **Conditional volatility is not available.** The generators never saved pathwise conditional volatility, and trailing volatility is not a substitute.

## Verification performed before publication (research side)

- Every mixture record's rebuilt daily, terminal and row-map SHA-256 equals the frozen research records (1,431 of 1,431).
- Every base record's daily and terminal arrays are bitwise equal to the frozen archives (1,113 of 1,113).
- **Weights:**
  - weights are exact, nonnegative and sum to one;
  - allocated counts equal the row-map candidate counts;
  - row indices are within bounds and never duplicated.
- Origin-known information and realized outcomes match the approved development data.
- Frozen terminal CRPS summaries are reproduced.
- The package reproduces the frozen S3 weights exactly, the frozen S4 weights within the tolerance, and the frozen exact Energy Score components.
- Portable reading and both examples succeed under Python 3.12 / NumPy 2.3.5.
- Synthetic tests cover corruption, missing files, path escape and mapping integrity.

## Restrictions

- **Data.** The data derive from the S&P 500 development-validation period. Redistribution beyond the named team needs the owner's approval.
- **License.** The repository currently has no license file; the license status is unresolved.
- **Exclusions.** Hedging checkpoints, Fan's packages, protected retrospective data and machine-specific paths are excluded by design.
