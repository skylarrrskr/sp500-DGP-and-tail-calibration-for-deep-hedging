# Data dictionary — ABCS_Tail_Calibration_20261205

**Units.** Returns are decimal log returns. Volatilities are daily standard deviations of decimal log returns and are never annualized. Dates are ISO trading dates.

**Row order.** Rows are ordered by `origin_index` (chronological). Every array and date field in a file shares that order.

**Origin index.** `origin_index` i counts validation forecast origins:
- the origin date is staged development row 711+i;
- origin 0 is 2015-12-30;
- the common dataset uses i = 20…207.

Do not use `origin_index` as a key with any other system. Match on dates instead.

## Causal availability categories

| Category | Meaning | May be used for |
|---|---|---|
| **A** | Known at the forecast origin (close of `origin_dates`) | State classification, calibration inputs at that origin |
| **B** | Predictive output generated at the origin by the frozen model | Same as A |
| **C** | Known only after the target period ends (`target_end_dates`) | Evaluation, and fitting once the target is complete. **Never** for classifying the market state or making a calibration decision at an origin before that origin's target has ended. |
| ID | Identifiers and provenance | — |

Because 30-day targets overlap, any calibration fitting, threshold estimation or evaluation must respect each row's `information_cutoff_dates` and `target_end_dates`. Row order alone is not enough. All rows are development-validation data, not independent test observations.

## Model files (`01_common_origins_188/*.npz`, `02_full_abc_origins_208/*.npz`)

Load with `numpy.load(path, allow_pickle=False)`. No file contains object arrays.

| Key | Shape / dtype | Category | Definition |
|---|---|---|---|
| `simulated_returns_30d` | [O, 10000] float64 | B | 30-day cumulative simulated log return per path. **A:** `log(P30/P0)` of the saved normalized price path (P0 = 100), the original scoring convention. **B/C:** sum of the 30 saved daily log returns. **S:** the selected candidate's saved forecast, bitwise identical to that candidate's row. |
| `realized_returns_30d` | [O] float64 | C | Realized 30-day cumulative log return from the first to the 30th trading return after the origin. |
| `historical_volatility_20d` | [O] float64 | A | Population standard deviation (`ddof=0`) of the 20 observed daily log returns ending on the origin date, inclusive. Daily units, not annualized. Same definition as the neural model feature. |
| `origin_dates` | [O] str | A | Forecast issue date; the forecast is issued after that day's close. |
| `information_cutoff_dates` | [O] str | A | Last date whose return was used. It equals `origin_dates`. |
| `target_start_dates`, `target_end_dates` | [O] str | ID | First and 30th trading dates of the target. A row's Category C values become available after `target_end_dates`. |
| `origin_index` | [O] int64 | ID | See above. |
| `model_id`, `method_type` | scalar str | ID | For example `B202` and `B`. |
| `seed` | scalar str | ID | `101`/`202`/`303`; `not_applicable` for A, which is shared across the three seed comparisons. |
| `source_artifact`, `source_artifact_sha256` | [O] str | ID | The original daily forecast file, relative to the daily-path store root, and its SHA-256. |
| `metadata` | scalar JSON str | ID | Conventions, categories and evidence notes. |

**Model S only:**

| Key | Category | Definition |
|---|---|---|
| `selector_seed` | ID | Selector seed. |
| `selected_model` [O] | A | `A`, `B` or `C`. |
| `selected_candidate_identity` [O] | A | For example `C101`. |
| `selected_candidate_artifact`, `selected_candidate_artifact_sha256` [O] | ID | Equal to `source_artifact` and its hash. |
| `candidate_mapping` | ID | For example A=A, B=B101, C=C101. |

## `03_baseline_metrics/baseline_statistics_30d.csv`

One row per model and origin: 7 ABC models × 208 origins plus 3 S × 188 origins. S rows equal the selected candidate's row for that origin. The column `source_candidate_identity` names the candidate.

| Columns | Category | Definition |
|---|---|---|
| `sim_mean`, `sim_median`, `sim_std_ddof0`, `sim_min`, `sim_max` | B | Statistics over the 10,000 cumulative returns of that row. `sim_std_ddof0` is the standard deviation of the 30-day **cumulative** return; it is neither historical volatility nor a daily conditional volatility. |
| `q01`, `q05`, `q10`, `q25`, `q50`, `q75`, `q90`, `q95`, `q99` | B | `numpy.quantile(..., method='linear')` (Hyndman–Fan type 7, NumPy's default): position (n−1)p in the sorted sample, with linear interpolation. Computed in float64 with NumPy 1.26.4. Recomputing with NumPy 2.3.5 gave bitwise-identical quantiles, medians, minima, maxima and ECDF values. `sim_mean` and `sim_std_ddof0` differed in the last bits for some rows (maximum relative difference 4.3e-16) because of summation order. Compare means and standard deviations with a tolerance, not with exact equality. |
| `n_paths`, `in_common_188` | ID | Path count (10,000) and membership flag for the common dataset. |
| `realized_return_30d` | C | As in the NPZ. |
| `frozen_crps_30d` | C | Original frozen per-origin CRPS (Continuous Ranked Probability Score) of the 30-day forecast. |
| `ecdf_le_at_realized`, `ecdf_lt_at_realized` | C | Fraction of paths ≤ the realized return and fraction strictly <, giving both tie conventions. This is ex-post evaluation information, not an input available at the origin. |

Values are written with Python `repr`, so they round-trip exactly to float64.

## `03_baseline_metrics/origin_distribution_parameters.csv` (Category B)

Saved forecast metadata for the 7 ABC models × 208 origins:

| Column | Definition |
|---|---|
| `next_return_conditional_mean` | The model's mean for the **next single daily return** at the origin. |
| `next_return_conditional_std` | The model's standard deviation for that next daily return. It is a one-day value, **not** 30-day volatility. |
| `student_t_nu` | Student-t degrees of freedom. |

For S, look up the row of `selected_candidate_identity`.

## Four different volatilities — do not interchange

1. `historical_volatility_20d` / `trailing_vol_20d_ddof0`: observed past 20-day volatility (Category A).
2. `next_return_conditional_std`: model-predicted volatility of the next daily return at the origin (Category B).
3. `sim_std_ddof0`: dispersion of the simulated 30-day cumulative returns (Category B).
4. Future pathwise daily conditional volatility: **not available.** It was never saved, and it has not been reconstructed in this package.

## `04_market_information/market_information.csv` (Category A; shared by all models)

One row for each of the 208 origins:

| Column | Definition |
|---|---|
| `origin_date`, `information_cutoff_date` | As above. |
| `window_first_date`, `window_last_date` | First and last dates of the 20-return window; the last date equals the origin date. |
| `return_01` … `return_20`, `date_01` … `date_20` | The 20 returns, oldest first, and their dates. |
| `trailing_mean_20d`, `trailing_vol_20d_ddof0` | Mean and volatility of those 20 returns. The volatility equals `historical_volatility_20d`. |
| `origin_adjusted_close` | Adjusted S&P 500 close on the origin date, in index points. The saved A paths start at a normalized 100, not at this value. |

## `05_selector_information/`

**`selector_decisions.csv`** has one row for each of the 651 frozen decisions: 217 origins (i = 20…236) × 3 seeds.

| Columns | Category | Definition |
|---|---|---|
| `score_window_origin_first`/`_last` | A | Origins i−20 … i−1. |
| `score_window_first_completion_date`/`_last_completion_date` | A | The dates those one-day targets completed; the last equals the origin date. |
| `mean_crps_1d_A/B/C` | A | The trailing means used by the rule. |
| `selected_model`, `selected_candidate_identity` | A | The frozen decision. |
| `in_common_30d_188`, `selected_artifact_30d` (+ SHA-256) | ID | Membership in the common 30-day dataset and the selected 30-day artifact. |
| `frozen_s_crps_1d/5d/30d` | C | Original S scores; empty where that horizon's origin is not available. |

**Other files:**
- `selector_config.json`: the frozen rule, warm-up (20 origins), eligibility, tie order and seed mapping.
- `selector_source_frozen.py`: the frozen code; its SHA-256 equals the Phase 3A freeze manifest.

Ex-post oracle outcomes are deliberately not included as inputs.

## `06_path_references/`

**`daily_path_manifest.csv`** lists the 4,746 original 1-, 5- and 30-day artifacts:

| Column | Definition |
|---|---|
| `model_id`, `seed`, `horizon`, `origin_index` | Identity of the forecast. |
| Dates | Origin, cutoff and target dates. |
| `relative_path`, `sha256`, `bytes` | Location relative to the store root, hash and size. |
| `array_key`, `array_shape`, `dtype` | Array `paths`, its shape and float64. |
| `representation` | A stores prices [10000, h+1]; B/C store daily log returns [10000, h]. |
| `initial_price_convention` | The price convention that applies to that artifact. |
| `model_sha256` | Hash of the model that produced the artifact. |

**`s_forecast_references.csv`** maps the 1,854 S forecasts to those artifacts. No paths are copied.

- **Model A daily returns.** These can be computed as `diff(log P)` from the saved prices. They match the original draws only to floating-point roundoff, not bitwise.
- **B/C prices.** These require an explicitly chosen P0, either 100 or the origin close. No convention is imposed.
