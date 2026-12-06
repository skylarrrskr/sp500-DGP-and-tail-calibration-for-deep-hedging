# ABCS team-integration report (local preparation; NOT approved for publication)

Date: 2026-12-05. Agent: Claude Code, taking over from OpenAI Codex. Status: local package prepared and verified; **stopped before any remote publication**.

Codex's ABC work is preserved and extended in place:
- reader, export, loader and tests;
- `PREPUBLICATION_REPORT.md` (unchanged);
- private model staging and guard audits (outside this checkout).

Codex's original files and their SHA-256 hashes are kept in a separate private directory outside the checkout.

**Unchanged.** Master Research Protocol V2, every frozen model, Model S, every forecast artifact and every research result.

**Not done.** No refit, retraining, new market paths, formal volatility reconstruction, calibration experiment, holdout access, Phase 3B/4 work or GitHub write.

## 1. Methods covered

| Method | Identity | Forecast artifacts |
|---|---|---|
| A | GJR-GARCH Student-t, 712 training returns, fit SHA-256 `77262f42…` | 678 saved (237/233/208 at horizons 1/5/30) |
| B101/B202/B303 | Neural volatility model, LR 0.0005, strict batch 128 | 678 each |
| C101/C202/C303 | Neural mean and volatility model, LR 0.001, strict batch 128 | 678 each |
| S101/S202/S303 | Original frozen selector over {A, B_seed, C_seed} | References only: 217/213/188 per seed |

**Evidence.** All results are development-validation evidence; validation data informed checkpoint, learning-rate and static-control selection. Model S did **not** consistently outperform C:
- C had lower 5- and 30-day CRPS than S in every seed.
- Relative to the ex-post best fixed candidate, S had negative oracle capture in all nine seed/horizon cases (Phase 3A-D, exploratory).

The 2026-12-03 holdout-isolation incident remains disclosed: the 238 retrospective observations were previously accessed and are not an untouched test.

## 2. Verified S artifact and path-reference manifest

`tools/build_private_bundle.py` ran under the canonical guard (audit `completed`, 0 blocked). Every check below passed before anything was written.

**Phase 2 and model checks**
- Phase 2 frozen manifest: selected rates are B 0.0005 and C 0.001. The path-manifest and staged-data hashes matched, and all seven model hashes matched.
- The Phase 3A freeze manifest's eight source and result hashes matched. Selector configuration: window 20, candidates A/B/C, no within-path switching.

**ABC artifacts (all 4,746)**
- SHA-256 and size match the frozen path manifest.
- Archive fields, float64 dtype, finite values, shape `[10000, h(+1)]`, representation and identity hash are as expected.
- Model A starts every path at 100.
- Origin, target-start and target-end dates match the staged 949-row calendar.
- Realized target equals the per-origin score CSV and the sum of staged validation returns (tolerance 1e-14), and is identical across all seven models.

**Model S (re-derived, not just copied)**
- Each decision was recomputed with the frozen `selector.decision` from the frozen one-day CRPS histories. All 651 decisions and all trailing means matched the frozen trace exactly.
- Window dates match. For each of the 1,854 paired rows, the selected artifact path matches and S/A/B/C CRPS equal the candidate scores exactly.

**Counts**

| Selector | Horizon 1 | Horizon 5 | Horizon 30 |
|---|---:|---:|---:|
| S101 | 217 | 213 | 188 |
| S202 | 217 | 213 | 188 |
| S303 | 217 | 213 | 188 |

- Total: 1,854 references, resolving to 1,474 distinct A/B/C artifacts.
- Seed mapping is enforced: S101 references only A, B101 and C101, and likewise for the other seeds.
- Origin dates are identical across seeds.

| Seed | Selected A | Selected B | Selected C |
|---|---:|---:|---:|
| 101 | 131 | 30 | 56 |
| 202 | 86 | 7 | 124 |
| 303 | 77 | 23 | 117 |

These counts are identical to the Phase 3A frozen frequencies.

**Bundle contents** (private; manifest with SHA-256 for every file):
- `manifests/abc_forecast_manifest.csv`, `manifests/s_forecast_references.csv`;
- `selector/source/{selector.py, phase3a_v2.py, phase3a_finalize.py}` with hashes equal to the freeze manifest;
- `selector/selector_config.json`, including the seed mapping;
- `selector/frozen/{freeze_manifest.json, post_finalization_integrity.json, PROPOSED_PHASE3B_CONFIGURATION.json}`;
- `restricted/selector_results/*`: trace, paired comparisons, score history and summaries;
- `restricted/abc_scores/*`;
- `restricted/origin_metadata.csv`;
- `models/*`;
- `reports/*`: Phase 2, Phase 3A recovery, read-only selector review, Phase 3A-D report and protocol, holdout incident, guard test failure.

## 3. Leyan-compatible export and loading interface

- **Interface.** `calibration_export.abc_inputs`, `s_inputs` and `CalibrationInputs.leyan_arrays()` return `simulated [origin, path]`, `realized [origin]` and `volatility [origin]`. These are the shapes checked by the `leyan` branch's `fit_calibration`, `predict_quantiles` and `summarize`.
- **Metadata per export.**
  - origin, cutoff, target-start and target-end dates;
  - method, seed and per-origin source candidate;
  - artifact SHA-256 and relative store path;
  - path-count policy;
  - definitions and the restricted-data notice.
- **Paths.** All 10,000 saved paths are kept. The interface accepts any path count. A first-k subset is allowed only when explicitly requested and is recorded; no silent downsampling.
- **Trailing volatility.** `ddof=0` standard deviation of the 20 observed returns through the origin date. It was verified identical to the neural feature definition for all 237 origins. The teammate must confirm that it matches their risk-classification definition and 75th-percentile cutoff procedure.
- **What was not done.** The teammate's calibration code was not executed; the shape contract was mirrored, not run. Splitting these 237 development-validation origins into calibration "development" and "test" subsets is a methodological decision for the team and owner. The retrospective holdout is not available for it.

## 4. Common-origin ABCS comparison interface

- `origins='selector_common'` restricts A/B/C to exactly the S origins:
  - 188 thirty-day origins, 2016-01-29 → 2016-10-25 (indices 20–207);
  - 213 five-day origins and 217 one-day origins.
- The full sets remain available with `origins='all'` (237/233/208).
- **Verification:** the common-origin exports equal the corresponding full-export rows, and the S dates equal the A/B/C common dates in every seed (section 8).

## 5. Daily paths and prices

- Daily paths are preserved through `include_daily=True`.
  - B/C daily returns are the saved values (`saved`).
  - A daily returns are log price ratios of the saved normalized prices (`derived_from_saved_prices`) and may differ from the original innovations by roundoff.
- Prices are produced only with an explicit initial-price convention (`normalized_100` or `actual_origin_adjusted_close`); there is no default.
- No path is clipped, truncated or removed. Extremes are preserved, as covered by a synthetic test.

## 6. Conditional volatility; Fan compatibility

- Volatility: see [VOLATILITY_RECONSTRUCTION_FEASIBILITY.md](VOLATILITY_RECONSTRUCTION_FEASIBILITY.md) and [PROPOSED_VOLATILITY_RECONSTRUCTION_PROTOCOL.md](PROPOSED_VOLATILITY_RECONSTRUCTION_PROTOCOL.md). Reconstruction is feasible in synthetic tests: A to 5.8e-14 relative, B/C bitwise. It is not approved for, and was not run on, the frozen collection.
- Fan's workflow: see [FAN_COMPATIBILITY_REQUIREMENTS.md](FAN_COMPATIBILITY_REQUIREMENTS.md). Compatibility is not established. Legacy origin 0 is 2017-11-16, which lies outside the ABC origin range 2015-12-30 → 2016-10-25. Legacy checkpoints were trained on data that included the holdout period.

## 7. Portability and environments

See [ENVIRONMENT.md](ENVIRONMENT.md).

- **Verified standalone reader.** The reader and export need NumPy only. They were verified under Python 3.11/NumPy 1.26.4 and Python 3.12.8/NumPy 2.3.5 without the research source.
- **NumPy-only neural inference.** The `weights.npz` exports are bitwise equal to the Keras checkpoints, and predictions match the original `NeuralGenerator` bitwise on synthetic inputs. This is a one-step predictor, not a portable path generator.
- **Not verified.** Full independent deployment of the original TensorFlow environment elsewhere, Python 3.13, and TensorFlow 2.21.0.

## 8. Tests and isolation audits

All guard audit logs and event streams are kept privately outside this checkout because they contain absolute local paths.

| Step | Environment | Result | Guard audit |
|---|---|---|---|
| Pre-run artifact snapshot | Research (guarded) | 4,851 files, 4,087,935,321 bytes | completed, 0 blocked |
| Synthetic tests, run 1 | Research (guarded) | 20 passed, 2 failed (synthetic-fixture defects: a 2-seed fixture, a float literal) | failed (preserved) |
| Synthetic tests, run 2 | Research (guarded) | 22 passed | completed, 0 blocked, no project data files opened |
| Synthetic tests | Python 3.12.8 / NumPy 2.3.5, no research source | 16 passed, 3 skipped (research-dependent) | not needed (synthetic only) |
| Bundle build and verification | Research (guarded) | All assertions passed (section 2) | completed, 0 blocked |
| Formal export verification | Research (guarded) | Passed; details below | completed, 0 blocked |
| Cross-environment reader check | Python 3.12.8 / NumPy 2.3.5 (guarded) | Passed; details below | completed, 0 blocked |
| Post-run snapshot comparison | Research (guarded) | 4,851 checked, 0 missing, 0 changed; 55 research source, protocol and legacy checkpoint hashes identical | completed, 0 blocked |

**Formal export verification** (research environment, 132 s, in memory; only a summary was written):
- **Bundle and ABC exports.** All 65 bundle files matched the bundle manifest. For each of the seven ABC models, the 30-day export has shape `[208, 10000]` and covers 2015-12-30 → 2016-10-25. CRPS recomputed from the exported arrays minus the frozen per-origin CRPS was exactly 0.0.
- **Selector-common subsets.** Each `selector_common` export (`[188, 10000]`, 2016-01-29 → 2016-10-25) equals rows 20–207 of the full export.
- **S exports.** S101/S202/S303 at horizons 1/5/30 have shapes `[217|213|188, 10000]`. Their CRPS minus the frozen S CRPS was exactly 0.0. Every 30-day S row is bitwise equal to the selected candidate's row, and the dates are identical across seeds and to the A/B/C common origins.
- **Selected counts at 30 days:**

  | Selector | A | B | C |
  |---|---:|---:|---:|
  | S101 | 102 | 30 | 56 |
  | S202 | 68 | 7 | 113 |
  | S303 | 57 | 23 | 108 |

- **Path subsets.** A path subset without explicit permission is refused. The explicit first-1,000 subset equals the first 1,000 columns.
- **Daily paths and prices.**
  - B/C: the sum of daily returns minus the cumulative return is 0.0.
  - A: that gap is at most 9.8e-16, and normalized-100 prices reconstructed from the derived returns differ from the saved prices by at most 1.0e-15 relative.
  - An implicit P0 is refused.

**Cross-environment check** (Python 3.12.8 / NumPy 2.3.5, only the guard module imported from the research tree; no other research module, TensorFlow or SciPy loaded):
- A, B101 (all origins), C303 (selector-common) and S101/S202/S303 30-day exports are bitwise identical to the research-environment exports, by SHA-256 of the simulated, realized, volatility and origin arrays.
- NumPy-only predictions of all six B/C models on the staged synthetic reference histories are bitwise identical to the original research `NeuralGenerator` outputs.

In the guarded processes, the only data files opened were frozen V2 artifacts and the staged 949-row development file. V1 tests and unrestricted pytest were not run.

## 9. Storage assessment

| Item | Bytes |
|---|---:|
| Original ABC path store (4,746 NPZ; not duplicated) | 4,080,055,035 (3.80 GiB) |
| Private bundle, total (65 files plus manifest) | 4,851,922 |
| – of which additional for Model S (S references, selector source, configuration, frozen metadata, restricted traces; 16 files) | 1,228,275 |
| – S references manifest alone | 420,670 |
| Models (A fit, six `.weights.h5`, six `weights.npz`, normalizers) | 186,027 |
| Synthetic parity fixtures | 545,172 |
| Restricted score tables and selector results | 2,116,623 |

- S adds about 1.2 MB and **no** path storage.
- Derived 30-day calibration arrays are built on demand (about 16.6 MB uncompressed per model and seed) and are not stored.
- No paid storage service was configured. The path store needs access-controlled private storage; Git is not suitable.

## 10. Exact outstanding publication requirements

1. **Repository settings.** The owner makes the repository private, or approves a private alternative, and grants push rights or a fork/PR route. On 2026-12-05 the repository was public, and the active account had pull-only access.
2. **Redistribution rights.** The owner obtains documented permission to redistribute the index data and derived values, scores, realized-return metadata, model weights and normalizers, and simulation paths; licence terms must be checked.
3. **File list.** The owner approves the exact list in [PUBLICATION_ALLOWLIST.md](PUBLICATION_ALLOWLIST.md), including whether Codex's report, which names a GitHub login and a teammate's repository commit, may be shared.
4. **Team agreements.** The team agrees on:
   - the base branch (do not overwrite `leyan` or `siyu`);
   - 10,000 versus 1,000 paths;
   - the trailing-volatility definition;
   - the development/test partition of the validation origins;
   - the storage location for paths and bundle.
5. **Fan's package.** Fan supplies the inference package with date and cutoff metadata. The owner decides the P0 convention, the day-0 σ convention, premium per origin and use of holdout-overlapping legacy weights. The volatility reconstruction protocol needs separate approval.
6. **Pre-push checks.** Re-check privacy and permissions immediately before any push, run the secret and absolute-path scan and the synthetic tests, and review `git diff`. Never force-push.

**STOP:** awaiting explicit owner approval before any remote action.
