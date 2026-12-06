# Outstanding compatibility requirements for Fan's deep-hedging workflow

Status: documentation only. No legacy replay was executed. No hedging model was loaded or run, no protected data was opened, and Phase 4 was not started. Compatibility is **not** established.

## 1. Sources inspected (source code and documentation only)

- The local legacy package in the research project:
  - `sec55_sp500/{README.md, config.json, models.py, experiment.py, market.py, paper_hedge.py}`;
  - `sec55_sp500/checkpoints/manifest.json`.
- Codex's earlier repository-tree and documentation review of Fan's repository at commit `d41748862745a4b435e0d7e964a86a854bf194be`, as recorded in `PREPUBLICATION_REPORT.md`.

`market.window_data` opens `data/processed/*`, which holds the full price history including post-origin returns. It was not called. `common.replay` and `Experiment(...)` were not executed.

## 2. Documented legacy interface

**`models.market_data(prices, vol, strike=100)`**
- Requires aligned float arrays of shape `[N, 31]`, covering day 0 through day 30.
- Prices must be positive and finite; volatility must be non-negative and finite.
- The volatility is a **daily** return standard deviation.

**Values read at the decision days 0, 5, 10, 15, 20 and 25:**
- price and σ;
- features `log(spot)` and `252*σ²`;
- Black–Scholes liability marks with total volatility `σ*sqrt(30 - day)`;
- special premium arithmetic when `spot[:, 0] == strike`.

**Day-0 σ.** The legacy GARCH convention puts the filtered origin-day σ at column 0.
- The B/C neural wrapper instead repeats the σ of return 1 at day 0.
- Day 0 enters both the features and the liability/premium, so this difference is material. See [VOLATILITY_RECONSTRUCTION_FEASIBILITY.md](VOLATILITY_RECONSTRUCTION_FEASIBILITY.md).

**Units.**
- Experts and Novel_model_1 use `S0 = K = 100`.
- The paper Deep Hedging checkpoint reads the **absolute** log index level: `paper_features` rescales by `original_spot / 100`. It therefore needs the actual index level at the origin.

**Contract constants in `checkpoints/manifest.json`.**
- `window_id = 0`.
- Premium `q = 1.2603…`, derived from the origin-0 calibration σ0.
- `scale` and `budget` for Novel_model_1.

All of these are tied to the legacy origin-0 calibration, not to ABC origins.

**Bundled checkpoints.** Only the origin-0 checkpoints are bundled: `C_1`, `P_1`, `Novel_model_1_seed_1` and `paper_semi_recurrent`. The README states that the other windows' checkpoints are not bundled and that the 300-contract neural result remains open.

## 3. Date mismatch

| Item | Date |
|---|---|
| Legacy origin 0 (`window_id = 0`), per the legacy README and Phase 3B V1 protocol W00 | 2017-11-16 |
| Approved ABC 30-day forecast origins | 2015-12-30 → 2016-10-25 (208 origins) |
| ABC targets | 2015-12-31 → 2016-12-07 |

No ABC artifact can be matched to legacy origin 0. Integer origin IDs mean different things in the two systems; for example, ABC `origin_index` 0 is 2015-12-30. They must never be used as a join key.

The legacy origin-0 policies were trained on GJR-GARCH paths fitted to 1,187 returns ending 2017-11-16. That window includes the 238-observation retrospective holdout segment. Using those policies is therefore a data-isolation and Phase 4 decision, not an integration detail.

## 4. Requirements to resolve before any compatibility claim

1. **Weight metadata.** Fan supplies the actual inference package: weights per origin together with explicit metadata for each weight file, giving the origin date, information cutoff, contract start and end dates, premium, scale and budget, and normalization conventions. Matching must use dates and cutoffs, never row IDs.
2. **Overlap decision.** The owner decides whether any legacy weights trained on data overlapping the development-validation or holdout periods may be used at all. The PROJECT_CONTEXT notes that sec55 windows 1–9 overlap the DGP validation block.
3. **Initial price convention.** Choose `normalized_100` or `actual_origin_adjusted_close` per model. Saved A prices are normalized to 100. B/C have no saved prices, and `calibration_export.initial_prices` refuses to proceed without an explicit choice.
4. **Day-0 σ convention**, and approval of [PROPOSED_VOLATILITY_RECONSTRUCTION_PROTOCOL.md](PROPOSED_VOLATILITY_RECONSTRUCTION_PROTOCOL.md). Saved artifacts contain no `[N, 31]` σ arrays.
5. **Contract alignment.** Each 30-day contract runs day 0 = origin close through day 30 = the 30th trading return. ABC 30-day targets match this (`target_start` = the next trading day, `target_end` = the 30th). Fan must confirm the same calendar and that decision days are trading-day offsets.
6. **Premium and liability.** The legacy premium comes from the origin-0 calibration σ0. For ABC origins, a premium definition per origin and per model is a methodological decision.
7. **Parity issue.** The known frozen-hedge parity discrepancy (`quickstart.py sp500` fails on 7 of 16 paths, maximum absolute difference 4.379e-5, root cause unknown) remains open. Tolerances must not be relaxed.
8. **Environment.** The legacy package pins TensorFlow 2.20.0, Keras 3.10.0 and NumPy 1.26.4. The teammate pins TensorFlow 2.21.0 and NumPy 2.3.5. Loading legacy `.npz`/`.h5` hedge weights under TensorFlow 2.21 is unverified.
9. **Authorization.** Phase 4 (downstream hedging) and any legacy historical replay remain unauthorized.
