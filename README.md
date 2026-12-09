# CSCD92 S&P 500 market generation, tail calibration, and hedging

Siyu's generators simulate possible S&P 500 paths. Leyan's calibration tests whether adjusting the spread of those forecasts improves the 5% downside estimate for 30-trading-day log returns. A single-contract case study uses Fan's fixed hedging policy to compare the P&L forecasts from original and calibrated C101 paths with the realized replay.

## Market generators

| Generator | How it produces forecasts |
| --- | --- |
| A | GJR-GARCH with Student-t shocks. The same A forecast is used in all rounds. |
| B | Neural conditional-volatility generator. |
| C | Neural conditional-mean and conditional-volatility generator. |
| S3-Dynamic | Mixes A, B, and C using inverse average five-day Energy Scores from completed forecasts. |
| S4-5-Dynamic | Chooses mixture weights by minimizing the historical Energy Score of five-day daily-return vectors. |
| S4-30-Dynamic | Chooses mixture weights by minimizing the historical Energy Score of cumulative returns at days 5, 10, 15, 20, 25, and 30. This is S in the final calibration. |

The frozen delivery has 16 generator instances across 159 common 30-trading-day forecast dates, with 10,000 complete paths per instance and date. Each seed round (101, 202, or 303) pairs B and C with the corresponding mixtures. The three rounds share the same realized market history. Each mixture path is taken whole from one base generator using the frozen path map.

The delivery provides simulated cumulative returns, realized cumulative returns, and trailing 20-day historical volatility. The trailing volatility uses the 20 observed daily log returns through the forecast date, in daily units with `ddof=0`. Each realized 30-day return becomes available at the end of its target window. To inspect one instance, use Siyu's NumPy reader and the matching files from the team delivery. [Final generator README](https://github.com/skylarrrskr/tail-calibration/blob/siyu/abc_integration/package_docs/final_delivery/README.md) · [FinalDelivery reader](https://github.com/skylarrrskr/tail-calibration/blob/siyu/abc_integration/final_generators.py) · [Data dictionary](https://github.com/skylarrrskr/tail-calibration/blob/siyu/abc_integration/package_docs/final_delivery/DATA_DICTIONARY.md)

## Tail calibration and evaluation

For A, B, and C, fit the spread multipliers by minimizing 5% pinball loss on 76 fitting dates. The rolling validation within Fit selects how much of the fitted adjustment to apply. The calibration preserves the simulated mean and scales the deviations around it. The fixed version uses one multiplier per forecast series. The grouped version uses trailing volatility to choose the multiplier. The fitted grouped and fixed rules coincide for A, B, and C in this evaluation.

For S4-30-Dynamic, the fixed comparison uses an average of the ABC multipliers weighted by S's component shares in Fit. The grouped comparison applies the matching ABC multiplier to each path according to its source, scaling around that component's mean within the mixture. The evaluator then recomputes the mixture's 5% quantile.

Compare original, fixed, and grouped forecasts for A, B, C, and S4-30-Dynamic on the same 76 evaluation dates in each seed round. Report 5% pinball loss and how often the realized return falls below the forecast quantile. The generator models and the calibration analysis use development-period data, and the 30-day target windows overlap. The seed rounds show how results vary with the fitted generators on a shared market history.

B has the lowest calibrated pinball loss in all three seed rounds. S4-30-Dynamic's component calibration improves on its original forecasts in all three rounds and gives scores close to the fixed component-average comparison.

## Run the final comparison

Use Python 3.13 with `uv` from the repository root. Place the course team's access-controlled input files at the following local paths.

| Input | Local path |
| --- | --- |
| A, B, and C forecast arrays | `data/CSCD92_ABCS_Team_Handoff/01_Tail_Calibration_Data/02_full_abc_origins_208/` |
| Final S4-30 delivery and its component forecasts | `data/CSCD92_Final_Market_Generators_20261208/` with `02_Tail_Calibration_Data/` and `07_Manifests/delivery_manifest.csv` |
| Fan hedge archive, historical inputs, and C101 daily paths for the case study | `data/fan_origin_071/` |

Fit the ABC scales on the 76 eligible fitting dates and save the earlier joint fit used for the S benchmarks. The evaluator uses the ABC scales for S component calibration and for the fixed scale weighted by S's fitting-period composition.

```powershell
$tailABC = "data\CSCD92_ABCS_Team_Handoff\01_Tail_Calibration_Data\02_full_abc_origins_208"
$tailS = "data\CSCD92_Final_Market_Generators_20261208"
$tailABCParams = "runs\abc_fit_76_rolling\parameters.json"
$tailSParams = "runs\final_market_generators\fit_only_tradeoff\parameters.json"

uv run --python 3.13 --with-requirements requirements.txt python -B -m tail_calibration.fit_tail_calibrator $tailABC $tailABCParams --abc-rolling-fit-dates 76
uv run --python 3.13 --with-requirements requirements.txt python -B -m tail_calibration.fit_tail_calibrator $tailS $tailSParams --balance-seeds
uv run --python 3.13 --with-requirements requirements.txt python -B -m tail_calibration.evaluate_tail_calibrator $tailS $tailSParams --abc-data-dir $tailABC --s-component-parameters $tailABCParams --abcs-report-dir "runs\abcs_report_figures"
```

The combined figures show pinball loss, breach rates, and forecast quantiles alongside realized returns by seed round. The individual score tables can be saved with the following commands.

```powershell
uv run --python 3.13 --with-requirements requirements.txt python -B -m tail_calibration.evaluate_tail_calibrator $tailABC $tailABCParams --scores-csv "runs\abc_fit_76_rolling\scores.csv"
uv run --python 3.13 --with-requirements requirements.txt python -B -m tail_calibration.evaluate_tail_calibrator $tailS $tailSParams --s-component-parameters $tailABCParams --scores-csv "runs\s4_30_component_calibration\scores.csv"
```

## Reproduce the C101 case study

The replay uses the saved ABC parameters and files from the team share. Place `development_949.csv`, C101's `origin_133.npz`, `origin_071_verification.json`, `origin_071_daily_inputs.csv`, and `02_SP500_30D_Legacy_Simpler_300.zip` in `data/fan_origin_071/`.

```powershell
uv run --python 3.13 --with-requirements requirements.txt --with tensorflow==2.21.0 --with scipy==1.17.0 python -B -m tail_calibration.fan_integration
```

The case study saves a CSV, PDF, and PNG in `runs/fan_071_abc/`. It checks the reconstructed P&L against the archived replay, then scores the original and calibrated P&L forecasts against the same realized outcome. The calibrated paths give a smaller absolute median P&L error and lower 5% pinball loss for this contract.

## Source files

| File | Purpose |
| --- | --- |
| [`tail_calibrator.py`](tail_calibration/tail_calibrator.py) | Loads forecasts, aligns dates, and defines the calibration and loss functions. |
| [`fit_tail_calibrator.py`](tail_calibration/fit_tail_calibrator.py) | Fits the scales and saves the parameters. |
| [`evaluate_tail_calibrator.py`](tail_calibration/evaluate_tail_calibrator.py) | Scores the forecasts and produces the comparison figures. |
| [`fan_integration.py`](tail_calibration/fan_integration.py) | Replays the fixed hedge on the original, calibrated, and realized paths. |

Keep the team inputs in the local `data/` folder and the fitted parameters and outputs in `runs/`.
