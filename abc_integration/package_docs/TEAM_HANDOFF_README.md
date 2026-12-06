# CSCD92 ABCS team handoff

This folder holds frozen S&P 500 forecast data from four return generators, for tail calibration. Nothing here was refitted, retrained or re-simulated.

> Restricted: these files contain real S&P 500 returns and values derived from them. Keep them inside the team; do not post them publicly.

```
CSCD92_ABCS_Team_Handoff/
  TEAM_HANDOFF_README.md      this file
  SHARING_MANIFEST.json       size and SHA-256 of every shared file
  01_Tail_Calibration_Data/   calibration arrays and supplementary tables (about 247 MiB)
  02_Full_Daily_Paths/        the 4,746 original daily forecast files (about 3.80 GiB; optional)
```

## Leyan: what you need to start

You need only `01_Tail_Calibration_Data/01_common_origins_188/` and the files at the top of `01_Tail_Calibration_Data/`: `README.md`, `DATA_DICTIONARY.md` and `example_load.py`.

```python
import numpy as np
z = np.load('01_Tail_Calibration_Data/01_common_origins_188/C101.npz', allow_pickle=False)
simulated  = z['simulated_returns_30d']      # [188, 10000]  [origin, path]
realized   = z['realized_returns_30d']       # [188]         [origin]
volatility = z['historical_volatility_20d']  # [188]         [origin]
origin_dates, target_end_dates = z['origin_dates'], z['target_end_dates']   # same row order
```

These three arrays have the shapes that `calibration.py` on the `leyan` branch expects. To check the package and see every step, run `python 01_Tail_Calibration_Data/example_load.py`. It needs only NumPy and works with 1.26 and 2.3.

## The two datasets

| Folder | Models | Origins | Use |
|---|---|---|---|
| `01_common_origins_188/` | A, B101, B202, B303, C101, C202, C303, S101, S202, S303 | 188 (2016-01-29 → 2016-10-25) | Direct A/B/C/S comparison on identical dates |
| `02_full_abc_origins_208/` | A, B×3, C×3 | 208 (2015-12-30 → 2016-10-25) | All saved base-model origins. S is not included: its first 20 origins are warm-up. |

**The models**

| ID | Model |
|---|---|
| A | GJR-GARCH with Student-t shocks; one fitted model, no seed |
| B | Model A's mean with a neural volatility network; learning rate 0.0005 |
| C | Neural mean and volatility networks; learning rate 0.001 |
| S101/S202/S303 | Frozen selector over {A, B_seed, C_seed} |

B and C were trained with strict batch size 128.

**Paths.** Every origin keeps all **10,000** simulated paths. Nothing was clipped, removed or resampled. Model A's left tail is heavy: its lowest 30-day value is about −2.83. If you run 1,000-path experiments, choose the subset explicitly in your code and record the choice.

## Conventions

- **Units.** Decimal log returns.
- **30-day cumulative return.**
  - A: `log(P30/P0)` of the saved price path, where P0 = 100 (normalized).
  - B/C: sum of the 30 saved daily log returns.
  - S: the selected model's forecast, unchanged.
- **Dates.** The forecast is issued after the close of `origin_dates`; the information cutoff is the same date. The target runs from `target_start_dates` (the next trading day) to `target_end_dates` (the 30th trading return).
- **Historical volatility** (`historical_volatility_20d`).
  - The population standard deviation (`ddof=0`) of the 20 observed daily log returns ending on the origin date, inclusive.
  - In daily units, **not annualized**.
  - The same definition as the neural model's input feature. Please confirm it matches your risk-classification rule.

## Supplementary information (optional)

| Folder | Contents |
|---|---|
| `03_baseline_metrics/` | Pre-calibration statistics per model and origin: mean, median, standard deviation, minimum, maximum, and the 1/5/10/25/50/75/90/95/99% quantiles (`numpy.quantile`, linear method). Also realized return, frozen CRPS and the empirical CDF at the realized return. A second file gives each model's next-day conditional mean, standard deviation and t degrees of freedom. |
| `04_market_information/` | For each origin: the 20 past returns and their dates, the 20-day mean and volatility, and the origin close. |
| `05_selector_information/` | All 651 frozen S decisions, the 20-day score windows, and the selector rule and code. |
| `06_path_references/` | Manifest of the daily files, plus the S → daily-file references. |

## Causal use of the fields

| Category | Fields | Available | Use for calibration decisions |
|---|---|---|---|
| A | Dates, historical returns and volatility, origin close, completed selector scores, S selection | At the origin | Yes |
| B | Simulated returns, quantiles, predicted parameters | At the origin | Yes |
| C | `realized_returns_30d`, frozen CRPS, the ECDF at the realized value | Only after `target_end_dates` | Never at an origin before its target has ended |

Because 30-day targets overlap, a split by row number alone is not causal. Use the cutoff and target-end dates when you fit thresholds or scales and when you evaluate.

## Model S and the daily paths

- Each S row was copied from the selected candidate's forecast. `selected_candidate_identity` and `source_artifact` say which forecast.
- `source_artifact` is a path relative to `02_Full_Daily_Paths/`. To open the original daily file behind any row, run:

  ```
  python 01_Tail_Calibration_Data/example_load.py --store 02_Full_Daily_Paths
  ```

- S has no separate daily files; its references point to the A/B/C files.
- Daily files store the following. Check each file's SHA-256 against `06_path_references/daily_path_manifest.csv`.
  - A: prices `[10000, h+1]` starting at 100.
  - B/C: daily log returns `[10000, h]`.
- To build B/C prices you must choose P0 yourself, either 100 or the actual origin close in the market table.

## Limitations

- **Development-validation data only.** The 2015-12-31 → 2016-12-07 validation period was already used to choose the models and learning rates. These data are not an independent test set, and the three seeds share one market history.
- **Frozen results.**
  - S improves on A at the longer horizons.
  - S does **not** consistently beat C: C had lower 5- and 30-day CRPS than S in all three seeds.
  - The oracle analysis shows only ex-post complementarity.
- **Calibrating S.** Calibrating S's chosen forecast is different from re-selecting generators with calibrated scores. The frozen S rule uses the original scores.
- **Missing volatility trajectories.** Future pathwise daily conditional volatility trajectories were never saved and are not provided. Do not substitute historical volatility for them.
- **Holdout excluded.** The retrospective holdout period (2016-12-08 onward) is not included.
