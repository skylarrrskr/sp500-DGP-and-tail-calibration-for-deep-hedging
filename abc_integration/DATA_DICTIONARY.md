# Frozen ABCS data dictionary (development-validation only)

Updated 2026-12-05 (Claude takeover), extending Codex's ABC dictionary with Model S, the reference manifests and the Leyan-compatible export. The original Codex version is preserved outside this checkout together with its SHA-256.

**Scope.**
- Every forecast covers the 237-observation validation segment: origins from 2015-12-30, targets 2015-12-31 to 2016-12-07.
- These data informed model, learning-rate and static-control selection. They are development evidence, not an independent test.
- The 238-observation retrospective holdout is not included anywhere.

## Saved forecast artifacts (A/B/C; Model S references them)

| Field | Source, shape and dtype | Units and alignment | Availability and limitations |
|---|---|---|---|
| Model, seed | NPZ metadata `model`, `identity`; `abc_forecast_manifest.csv` `candidate_id`/`seed`/`learning_rate`/`model_sha256` | A has no neural seed. B uses LR 0.0005 and C uses LR 0.001, each with seeds 101/202/303 (strict batch 128). | Saved. Verify the identity hash against the official frozen manifest. |
| Origin and information cutoff | Metadata `origin_date`; manifest `information_cutoff_date` | The forecast is issued after the close of the origin date, and the cutoff equals the origin date. A used validation returns `[:i]`; B/C used returns `[:712+i]`, so the last return used is the origin-date return. | The cutoff follows from the code (verified). It is not a separate timestamp or time zone. |
| Target dates | Metadata `target_start_date`/`target_end_date` | First through h-th trading return after the origin | Saved. Intermediate dates come from the staged development calendar. |
| Path identity | NPZ row 0..9999, artifact SHA-256, RNG `SeedSequence([20261129,h,origin_index])` | Local to one model/origin/horizon artifact | There is no global path ID. The same row index in different artifacts is not the same scenario. |
| Daily simulated returns | B/C: `paths` float64 `[10000,h]`. A: `paths` prices float64 `[10000,h+1]`. | Decimal log return per trading day | B/C are saved directly. For A, returns are `diff(log P)` and are flagged `derived_from_saved_prices`: within roundoff of the original innovations, but not bitwise. |
| Cumulative return | Derived float64 `[10000]` | Decimal log return over h sessions | B/C: sum of the daily returns. A: `log(P[h]/P[0])`. This is the original scoring convention; verified by CRPS re-scoring with zero difference. |
| Initial price | A: first column = 100. B/C: none. | A uses a normalized scale. | `initial_prices(..., convention)` requires `normalized_100` or `actual_origin_adjusted_close` and has no default. |
| Daily prices | A: saved `[10000,h+1]`. B/C: not saved. | Day 0 through day h | `daily_prices` reconstructs only from an explicit P0. Roundoff may differ by computation order. |
| Conditional volatility paths | Not saved | Daily return standard deviation | Not available. Reconstruction is feasible (see `docs/VOLATILITY_RECONSTRUCTION_FEASIBILITY.md`) but not approved. It is never replaced by trailing volatility. |
| Day-1 distribution parameters | Metadata `conditional_mean`, `conditional_std`, `nu` | Decimal day-1 mean and standard deviation; Student-t degrees of freedom | Saved for the origin only, not along the path. |
| Realized target | Metadata `realized`; `restricted/origin_metadata.csv` `realized_h{1,5,30}` | Cumulative decimal log return over the target window | Restricted: these are realized validation returns. |

## Model S (original frozen selector)

| Field | Source | Meaning |
|---|---|---|
| `selector_id`, `selector_seed`, `candidate_set` | `s_forecast_references.csv` | Frozen mapping: S101 = {A, B101, C101}, and likewise for 202 and 303. |
| `score_window_first_target_date` / `score_window_last_target_date`, `score_window_length` = 20 | Same | The 20 one-day CRPS values of origins i−20..i−1. All of them were completed by the cutoff of origin i. |
| `selected_model`, `selected_candidate_id` | Same | Argmin of the trailing mean one-day CRPS, with tie order A/B/C. The selection is applied to every horizon at that origin, with no within-path switching. |
| `store_relpath`, `sha256`, `bytes` | Same | The selected candidate's original artifact. The paths are not duplicated. |
| Trailing means, realized values, S and comparator CRPS | `restricted/selector_results/selection_trace.csv`, `paired_comparisons.csv` | Frozen Phase 3A outputs; restricted. |

**Reference counts per seed.** 217 one-day, 213 five-day and 188 thirty-day; 1,854 in total. They resolve to 1,474 distinct A/B/C artifacts.

## Leyan-compatible export (`calibration_export.CalibrationInputs`)

| Field | Shape and dtype | Definition |
|---|---|---|
| `simulated` | `[origin, path]` float64 | Cumulative log returns. All 10,000 saved paths are kept. A first-k subset is allowed only with `allow_path_subset=True` and is recorded as `first_k_explicit`. |
| `realized` | `[origin]` float64 | Realized cumulative target (restricted). |
| `trailing_vol_20d` | `[origin]` float64 | Population standard deviation (`ddof=0`) of the 20 observed decimal log returns through the origin date, inclusive. Identical to the neural feature. The teammate must confirm this matches their risk-classification definition and cutoff. |
| `origin_dates`, `information_cutoff_dates`, `target_start_dates`, `target_end_dates` | `[origin]` str | As above. |
| `method`, `selector_seed`, `source_candidate_ids`, `artifact_sha256`, `store_relpaths` | Per export / per origin | Identity and provenance. For S, the source candidate varies by origin. |
| `origin_set` | str | `all_saved_origins` (A/B/C: 237/233/208 origins) or `selector_common` (the S origins; 188 at 30 days). |
| `daily_log_returns` (optional) | `[origin, path, h]` float64 | Daily paths with per-origin source flags. |

## Sizes

**ABC artifacts.** 4,746 files, 4,080,055,035 bytes (3.80 GiB):
- one-day: 237 files per model;
- five-day: 233 files per model;
- thirty-day: 208 files per model.

A 30-day artifact is about 2.2–2.3 MB.

**Private bundle.** Measured sizes are in the integration report.

**Derived exports.** A 30-day array of 208 origins × 10,000 paths of float64 is about 16.6 MB uncompressed per model.
