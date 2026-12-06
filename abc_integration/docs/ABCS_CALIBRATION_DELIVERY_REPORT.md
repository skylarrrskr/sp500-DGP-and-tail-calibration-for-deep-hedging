# ABCS tail-calibration data delivery: preparation report (2026-12-06)

Status: the actual local data package is generated and verified. **Nothing has been shared, uploaded or pushed.** Delivery needs owner approval of redistribution rights and of the recipients.

**Inputs.** The package was built only from the official frozen collection of 2026-12-05:
- A;
- B with learning rate 0.0005 and C with learning rate 0.001, each with seeds 101/202/303 and strict batch size 128;
- the original Model S.

**Unchanged.** No model, selector, forecast artifact or Master Research Protocol V2 file was modified.

**Not done.** No new paths, random-number replay, volatility reconstruction, calibration run, Phase 3B/4 work or holdout access.

## 1. Package

The package is the local private directory `ABCS_Tail_Calibration_20261205/`. The absolute path is reported to the owner only. It holds 29 files plus `manifest.json`, totalling 259,426,328 bytes (247 MiB). `manifest.json` lists every file with its size and SHA-256.

| Folder | Files | Rows × paths |
|---|---|---|
| `01_common_origins_188/` (**primary; give to Leyan first**) | A, B101–B303, C101–C303, S101–S303 `.npz` (about 14.4 MB each) | 188 × 10,000; origins 2016-01-29 → 2016-10-25 |
| `02_full_abc_origins_208/` | A, B×3, C×3 `.npz` (about 15.95 MB each) | 208 × 10,000; origins 2015-12-30 → 2016-10-25 |
| `03_baseline_metrics/` | `baseline_statistics_30d.csv` (2,020 rows), `origin_distribution_parameters.csv` (1,456 rows) | — |
| `04_market_information/` | `market_information.csv` (208 rows) | — |
| `05_selector_information/` | `selector_decisions.csv` (651 rows), `selector_config.json`, `selector_source_frozen.py` | — |
| `06_path_references/` | `daily_path_manifest.csv` (4,746 artifacts), `s_forecast_references.csv` (1,854), `ONEDRIVE_DAILY_PATHS.md` | — |
| Root | `README.md`, `DATA_DICTIONARY.md`, `example_load.py`, `manifest.json` | — |

**Minimum delivery to begin calibration:** `01_common_origins_188/`, `README.md`, `DATA_DICTIONARY.md`, `example_load.py` and `manifest.json`.

**Superseded first build.** A first build is preserved unchanged as `ABCS_Tail_Calibration_20261205_build1_superseded/`. Its data files are byte-identical to the final build. Only `DATA_DICTIONARY.md` and `example_load.py` differ: the first build overstated cross-version equality of means and standard deviations (see section 3).

## 2. Conventions (summary; full detail in the package DATA_DICTIONARY.md)

- **Cumulative return.**
  - A: `log(P30/P0)` from saved prices with P0 = 100.
  - B/C: sum of the 30 saved daily log returns.
  - S: the selected candidate's saved forecast.
- **Historical volatility.** Population standard deviation (`ddof=0`) of the 20 daily log returns ending on the origin date, inclusive. Daily units, not annualized.
- **Causal categories.**
  - A: known at the origin.
  - B: predictive output at the origin.
  - C: known only after `target_end_dates`. This covers realized returns, frozen CRPS and the empirical CDF at the realized value.
- **Model A.** Shared across seeds; its `seed` is `not_applicable`.
- **Not in the package.** Pathwise daily conditional volatility (never saved). The four distinct volatility concepts are documented separately.

## 3. Verification of the saved files

The independent verifier read the files back from disk and passed every check. It ran under the guard, with the audit `completed` and 0 blocked attempts.

**Package and frozen integrity**
- All 29 file hashes match `manifest.json`, and there are no extra or missing files.
- All seven model hashes and the eight Phase 3A source and result hashes match.
- Every `source_artifact_sha256` matches the frozen path manifest.

**Structure**
- Origins are exactly 20–207 (common) and 0–207 (full), chronological, with no duplicates.
- Arrays are float64 `[n, 10000]`, all finite, with no object arrays; every file loads with `allow_pickle=False`.
- Origin, cutoff and target dates match the staged calendar.
- Within each dataset, realized returns and historical volatility are identical across all methods.
- The common files equal rows 20–207 of the full files.

**Cumulative returns and CRPS**
- Cumulative returns recomputed directly from all 7 × 208 original artifacts are **bitwise identical** to the saved arrays.
- Realized returns equal the artifact metadata and the staged sums.
- CRPS recomputed from the saved arrays minus the frozen CRPS is **exactly 0** for all 10 methods.

**Model S**
- All 564 S rows (3 × 188) are bitwise equal to the selected candidate's row.
- The S baseline statistics equal the candidate's statistics.
- All 651 decisions were re-derived with the frozen rule, including the trailing means and window completion dates.
- S selections at 30 days:

  | Selector | A | B | C |
  |---|---:|---:|---:|
  | S101 | 102 | 30 | 56 |
  | S202 | 68 | 7 | 113 |
  | S303 | 57 | 23 | 108 |

**Tables**
- The baseline statistics (2,020 rows), origin parameters (1,456), market rows (208) and selector rows (651) were all recomputed and match.
- Each historical volatility window ends on the cutoff, before the target start.

**Extremes are preserved.** The range of the 30-day cumulative returns over the full 208 origins is:

| Model | Minimum | Maximum |
|---|---:|---:|
| A | −2.835 | 1.078 |
| B | −0.337 | 0.218 |
| C | −0.283 | 0.243 |

A's heavy left tail is retained without clipping.

**Portability** (Python 3.12.8 / NumPy 2.3.5, isolated mode, no research code)
- `example_load.py` passed using the package files only.
- It also passed under the guard with `--store` pointing at the original daily artifacts.
- Recomputed under NumPy 2.3.5, these are bitwise identical: all quantiles, medians, minima, maxima and ECDF values.
- `sim_mean` and `sim_std_ddof0` differ in the last bits for 1,142 and 657 of 3,336 rows (maximum relative difference 4.3e-16, from summation order). This is documented; use tolerance comparisons.

**Frozen research artifacts**
- After all work, the pre-run snapshot of 4,851 files showed 0 missing and 0 changed.
- The 55 research source, protocol and legacy-checkpoint hashes are identical.

**Tests**
- The guarded synthetic suite passed 24 tests in the research environment.
- Under Python 3.12 / NumPy 2, 18 passed and 3 were skipped (they need the research source).

## 4. Daily paths (OneDrive)

The 4,746 original artifacts (4,080,055,035 bytes) currently sit inside the research folder, which OneDrive already syncs privately to the owner's account. Those parent folders also contain non-official candidates and checkpoints, so they must not be shared as they are.

**Recommended route.** Run `tools/stage_daily_paths.py` without `--dry-run` into a new private folder chosen by the owner, then share that folder privately.
- It needs about 3.80 GiB of extra disk space.
- The guarded dry run verified all 4,746 source hashes, confirmed 79 GB free and copied nothing.
- Placing the staging folder inside OneDrive starts an upload. That is the owner's decision.
- Model S needs no extra files.

## 5. Scientific caveats (also in the package README)

- S improves on A at longer horizons.
- S does not consistently outperform C: C beat S at the 5- and 30-day horizons in all seeds.
- The oracle diagnostics show ex-post complementarity only.
- All data are development-validation data that informed model selection.
- 30-day targets overlap.
- The seeds share one market history.
- The teammate's calibration split and method were not chosen or evaluated here.

## 6. Remaining blockers

1. Redistribution permission for the index data, realized returns and derived files, and confirmation of the recipients.
2. GitHub: the repository is still public and account `Nioki-Ma` is pull-only, so a push to `siyu` is impossible until access changes. See [GITHUB_SIYU_PUBLICATION_PLAN.md](GITHUB_SIYU_PUBLICATION_PLAN.md).
3. Leyan must confirm the volatility definition and the use of 10,000 paths.
4. Still pending and deliberately deferred:
   - volatility reconstruction protocol approval;
   - Fan compatibility requirements;
   - Day-0 convention.
