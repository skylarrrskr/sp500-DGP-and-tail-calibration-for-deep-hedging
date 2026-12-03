# Tail Calibration

For our CSCD92 project, we build on Fan's deep hedging work. We want to see if one adjustment for calm markets and another for volatile markets can improve forecasts of very low returns. Our first test uses Fan's Heston simulator. Our main test uses S&P 500 forecasts.

Buehler et al. use Heston paths to test hedges. We use the Heston setup to check forecasts first. The idea of treating the mean and spread separately comes from Quant GANs. [Deep Hedging](https://doi.org/10.1080/14697688.2019.1571683) and [Quant GANs](https://arxiv.org/abs/1907.06673).

## Main experiment on the S&P 500

Siyu compares three models for generating return paths. We use the selected model for all three calibration methods.

| Model | What it uses |
| --- | --- |
| A | GJR-GARCH with Student-t shocks |
| B | Model A's mean and a neural model for volatility |
| C | Neural models for both the mean and volatility |

1. On each forecast date, use data available that day to simulate 1,000 paths for the next 30 trading days. Save the date, split, simulated 30-day cumulative log returns, the actual 30-day cumulative log return, and volatility over the past 20 trading days. Use decimal returns throughout.
2. Use earlier dates for development and later dates for testing. Keep each 30-day outcome window inside its split. Group the dates by their past 20-day volatility. Our code uses the 75th percentile on the development set as the default cutoff. Keep the cutoff and scales fixed for the test.
3. Compare the original forecast, one scale for all dates, and a separate scale for each group. Try 0.8, 1.0, 1.2, and 1.5 on the development set. Each scale changes how far the 5% quantile is from the forecast mean. Choose the scale with the lowest 5% pinball loss.
4. Score all three methods on the same held-out dates. Report the number of dates, the 5% pinball loss, and how often the actual return falls below the predicted 5% quantile.

We hope the two scales help when the model gets the spread of returns wrong in different ways across the two groups. We look for lower pinball loss than both baselines and breach rates closer to 5%. If the results are similar or worse, we report that too. The S&P 500 test is pending. A replay with Fan's saved hedge is an optional follow-up.

## Heston pilot

We simulated one 10,000-day Heston history and trained a small model to forecast the next day. The model uses the simulator's current variance. We fitted the scales on one set of starting variance values and tested them on another. The variance cutoff was 0.04.

The global scale was 1.0, so its results match the original forecast. The group scales were 0.8 for ordinary variance and 1.2 for high variance. Each group had four test states with 1,000 Heston draws per state.

| Variance group | Original pinball loss | Group pinball loss | Original breaches | Group breaches |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 0.000995 | 0.000892 | 60 / 4,000 | 126 / 4,000 |
| High | 0.001997 | 0.001849 | 417 / 4,000 | 290 / 4,000 |

Group calibration lowered pinball loss by about 10.4% in ordinary states and 7.4% in high-variance states. Breach rates moved toward 5% in both groups. They were 3.15% and 7.25% after calibration.

This is a one-day pilot at selected states. The earlier rolling Heston protocol uses 949 training days, 238 validation days, and 30 test days. It uses inputs from the price history and saves the true Heston variance for evaluation. It calls for CRPS and 5% quantile loss at 1, 5, and 30 days.

## Run the Heston pilot

The simulator comes from `sec53_theoretical/market.py` in [Fan's repository](https://github.com/TheAnthology/tail-aware-deep-hedging/tree/d41748862745a4b435e0d7e964a86a854bf194be). In PowerShell, replace the example path with the folder that contains your local `sec53_theoretical` directory. Then run these commands from this project folder.

```powershell
$env:PYTHONPATH = 'C:\path\to\tail-aware-deep-hedging'
uv run --python 3.13 --with-requirements requirements.txt python -m dgp.heston_history
```
