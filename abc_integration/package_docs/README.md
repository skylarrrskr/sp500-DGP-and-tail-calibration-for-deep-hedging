# ABCS tail-calibration data package (2026-12-05)

Frozen S&P 500 30-day predictive distributions from four generators, ready for tail calibration. Nothing here was refitted, retrained or re-simulated. Every array comes from saved forecasts of the frozen models.

> **Restricted data.** These files contain realized S&P 500 returns and index-derived values from the development-validation period. Share them only with approved recipients; do not post them publicly.

## The models

| ID | Model |
|---|---|
| `A` | GJR-GARCH with Student-t shocks, fitted on 712 training returns. A has no seed. |
| `B101`, `B202`, `B303` | Model A's mean plus a neural volatility network; learning rate 0.0005; seed shown in the ID. |
| `C101`, `C202`, `C303` | Neural mean and volatility networks; learning rate 0.001. |
| `S101`, `S202`, `S303` | The frozen selector Model S. It compares A, B_seed and C_seed and picks one at each origin. |

**How Model S chooses.** At each origin, S picks the generator with the lowest mean one-day CRPS over the previous 20 completed one-day forecasts; ties go to A, then B, then C. S uses that generator's saved forecast for the whole 30-day path. S rows are copies of the selected candidate's forecast; S generated no new paths.

## Start here

You only need `01_common_origins_188/` to begin calibration.

```python
import numpy as np
z = np.load('01_common_origins_188/C101.npz', allow_pickle=False)
simulated  = z['simulated_returns_30d']      # [188, 10000] 30-day cumulative decimal log returns
realized   = z['realized_returns_30d']       # [188]  realized 30-day cumulative log return (ex post)
volatility = z['historical_volatility_20d']  # [188]  daily std of the 20 returns through the origin
dates      = z['origin_dates']               # same row order; also target_start_dates, target_end_dates
```

`python example_load.py` checks the package and shows every step: datasets, dates, baseline statistics, Model S information and market information. `python example_load.py --store <daily-path store>` also opens one original daily artifact.

**Paths.** Every file keeps all 10,000 simulated paths per origin. No path has been clipped, removed or resampled. If you want a 1,000-path experiment, select the paths explicitly in your own code and record that choice.

## Folders

| Folder | Contents |
|---|---|
| `01_common_origins_188/` | **Primary dataset.** A, B×3, C×3 and S×3 on the same 188 30-day origins (2016-01-29 → 2016-10-25). Use it for direct ABCS comparison. |
| `02_full_abc_origins_208/` | A, B×3 and C×3 on all 208 saved 30-day origins (2015-12-30 → 2016-10-25). S is not included, because it needs 20 days of warm-up scores. |
| `03_baseline_metrics/` | `baseline_statistics_30d.csv`: pre-calibration mean, median, standard deviation, minimum, maximum and the 1/5/10/25/50/75/90/95/99% quantiles; also realized return, frozen CRPS and the empirical CDF at the realized return (both ex post). `origin_distribution_parameters.csv`: next-day conditional mean, standard deviation and t degrees of freedom per model and origin. |
| `04_market_information/` | `market_information.csv`: for each origin, the 20 observed returns and their dates, the 20-day mean and volatility, and the origin close. It is shared by all models. |
| `05_selector_information/` | `selector_decisions.csv` (all 651 frozen S decisions with score windows and trailing mean CRPS), the selector configuration, and the frozen selector source. |
| `06_path_references/` | References for the 4,746 original daily forecast artifacts and the 1,854 S references, plus OneDrive notes. |
| `manifest.json` | Size and SHA-256 hash of every file. |

## Important caveats

- **Development-validation data only.** These 237 validation days (2015-12-31 → 2016-12-07) were used to select models and learning rates. They are not an independent test set.
- **Overlapping targets.** 30-day targets overlap, so neighbouring rows are dependent. Splitting by row number does not by itself make a split causal. Respect `information_cutoff_dates` and `target_end_dates` (see DATA_DICTIONARY.md, "Causal availability").
- **Seeds.** The three seeds share one market history; they are not independent samples.
- **Results so far.** S improves on A at longer horizons but does not consistently beat C: C had lower 5-day and 30-day CRPS than S in every seed. Oracle diagnostics show ex-post complementarity but no demonstrated causal selection skill. S is not the best-performing generator.
- **Applying calibration after S.** Calibrating S's chosen forecast after the frozen decision is different from re-selecting generators with calibrated scores. The frozen S rule uses the original uncalibrated scores.
- **Volatility definition.** `historical_volatility_20d` is the population standard deviation (`ddof=0`) of daily log returns. It is not annualized. Please confirm that it matches your risk-classification definition.
- **Not included.** The retrospective holdout period (2016-12-08 onward) is not in this package.
