"""Fit 30-day tail calibrators for all three seed rounds."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from tail_calibration.tail_calibrator import (
    ABC_CONTINUOUS_METHOD,
    ABC_ROLLING_METHOD,
    BALANCED_METHOD,
    CALIBRATION_METHOD,
    GUARDED_METHOD,
    MIN_COMPLETED_OUTCOMES,
    README_ABC_METHOD,
    README_SCALE_GRID,
    STRESS_FLOOR_METHOD,
    TAIL_LEVEL,
    VOLATILITY_PERCENTILE,
    describe_split,
    fit_calibrator,
    fit_coverage_floor,
    fit_raw_calibrator,
    fit_readme_grid,
    fit_rolling_weights,
    guard_scales,
    open_forecasts,
    overlap_support,
    split_dates,
)


def fit_parameters(data_dir, *, overlap_guard=False, balance_seeds=False, stress_floor=False,
                   readme_abc=False, abc_fit_dates=None, abc_rolling_fit_dates=None):
    # Use the same dates and volatility cutoff for all forecast series.
    abc_direct = readme_abc or abc_fit_dates is not None
    abc_rolling = abc_rolling_fit_dates is not None
    fit_window = abc_rolling_fit_dates if abc_rolling else abc_fit_dates
    abc_only = abc_direct or abc_rolling
    rounds, aligned_forecasts = open_forecasts(data_dir, abc_only=abc_only)
    forecasts = list(aligned_forecasts)
    shared = forecasts[0][1]
    fit, skipped, evaluation = split_dates(shared, fit_window=fit_window)
    volatility = shared["historical_volatility_20d"][fit]
    cutoff = float(np.quantile(volatility, VOLATILITY_PERCENTILE))
    high = volatility > cutoff
    actual = shared["realized_returns_30d"][fit]
    parameters = {
        "tail_level": TAIL_LEVEL,
        "volatility_cutoff": cutoff,
        "split": describe_split(shared, fit, skipped, evaluation),
        "fit_groups": {"ordinary": int((~high).sum()), "high": int(high.sum())},
        "models": {},
    }
    if fit_window is not None:
        parameters["fit_window"] = fit_window
    if abc_direct:
        parameters["method"] = README_ABC_METHOD if readme_abc else ABC_CONTINUOUS_METHOD
        if readme_abc:
            parameters["scale_grid"] = list(README_SCALE_GRID)
        fit_abc = fit_readme_grid if readme_abc else fit_raw_calibrator
        for model_id, _, mean, lower_tail, _ in forecasts:
            parameters["models"][model_id] = asdict(fit_abc(mean[fit], lower_tail[fit], actual, high))
        return parameters

    # Choose the adjustment weights before fitting the final scales.
    means = np.stack([forecast[2] for forecast in forecasts])
    lower_tails = np.stack([forecast[3] for forecast in forecasts])
    balanced = balance_seeds or stress_floor
    weights, validation_dates, validation_high = fit_rolling_weights(
        shared, means, lower_tails, fit, rounds, balance_seeds=balanced
    )
    method = CALIBRATION_METHOD
    if abc_rolling:
        method = ABC_ROLLING_METHOD
    elif stress_floor:
        method = STRESS_FLOOR_METHOD
    elif balance_seeds:
        method = BALANCED_METHOD
    elif overlap_guard:
        method = GUARDED_METHOD
    parameters["method"] = method
    parameters["rolling_validation"] = {"minimum_completed_outcomes": MIN_COMPLETED_OUTCOMES, **asdict(weights)}
    parameters["raw_models"] = {}
    if overlap_guard:
        parameters["overlap_support"] = overlap_support(shared, validation_dates, validation_high)
    if balanced or abc_rolling:
        parameters["rolling_validation"]["selection_origins"] = [str(date) for date in shared["origin_dates"][validation_dates]]
    if stress_floor:
        parameters["fit_scale_floors"] = {}

    # Save the direct fit and the final scales for each series.
    for model_id, _, mean, lower_tail, _ in forecasts:
        raw, fitted = fit_calibrator(mean[fit], lower_tail[fit], actual, high, weights)
        if overlap_guard:
            fitted = guard_scales(fitted, parameters["overlap_support"])
        scales = asdict(fitted)
        if stress_floor:
            floor = fit_coverage_floor(mean[fit], lower_tail[fit], actual)
            parameters["fit_scale_floors"][model_id] = floor
            scales = {name: max(scale, floor) for name, scale in scales.items()}
        parameters["raw_models"][model_id] = asdict(raw)
        parameters["models"][model_id] = scales
    return parameters


def main():
    # Write one parameter file for the later evaluation dates.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Siyu's final delivery root or an earlier forecast folder.")
    parser.add_argument("parameters_file", type=Path, help="JSON file to write with the fitted parameters.")
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--overlap-guard", action="store_true", help="Reduce adjustments when validation windows overlap.")
    policies.add_argument("--balance-seeds", action="store_true", help="Choose the tradeoff using rolling validation across all rounds.")
    policies.add_argument("--stress-floor", action="store_true", help="Add a minimum scale based on the largest fitting-period downside miss.")
    policies.add_argument("--readme-abc", action="store_true", help="Fit A, B, and C using the original README scale grid.")
    policies.add_argument("--abc-fit-dates", type=int, metavar="N", help="Fit continuous scales for A, B, and C on the latest N eligible dates.")
    policies.add_argument("--abc-rolling-fit-dates", type=int, metavar="N",
                          help="Fit A, B, and C on the latest N eligible dates and select shrinkage with rolling validation.")
    args = parser.parse_args()
    try:
        parameters = fit_parameters(
            args.data_dir, overlap_guard=args.overlap_guard, balance_seeds=args.balance_seeds,
            stress_floor=args.stress_floor, readme_abc=args.readme_abc, abc_fit_dates=args.abc_fit_dates,
            abc_rolling_fit_dates=args.abc_rolling_fit_dates
        )
        args.parameters_file.parent.mkdir(parents=True, exist_ok=True)
        args.parameters_file.write_text(json.dumps(parameters, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    for part, period in parameters["split"].items():
        if part == "last_fit_outcome":
            continue
        print(f"{part.capitalize()}: {period['count']} dates, {period['first_origin']} to {period['last_origin']}")
    print(f"Last fit outcome available by: {parameters['split']['last_fit_outcome']}")
    print(f"Daily volatility cutoff: {parameters['volatility_cutoff']:.6%}")
    print(f"Fit groups: {parameters['fit_groups']['ordinary']} ordinary, {parameters['fit_groups']['high']} high")
    if args.readme_abc:
        print(f"Original README scale grid: {parameters['scale_grid']}")
    elif args.abc_fit_dates is not None:
        print("ABC scales chosen by minimizing the fitting-period pinball loss over nonnegative scales.")
    else:
        rolling = parameters["rolling_validation"]
        print(f"Rolling validation: {rolling['ordinary_dates']} ordinary, {rolling['high_dates']} high")
        if args.balance_seeds or args.stress_floor:
            print("Adjustment selected using fitting-period rolling validation across all three rounds.")
        print(f"Global adjustment weight: {rolling['global_weight']:.2%}")
        print(f"Group adjustment weight: {rolling['group_weight']:.2%}")
    for group, support in parameters.get("overlap_support", {}).items():
        print(f"{group.capitalize()}: {support['non_overlapping_windows']} disjoint windows, "
              f"{support['adjustment_fraction']:.2%} of the proposed adjustment used.")
    for model_id, scales in parameters["models"].items():
        floor_label = f", fit_floor={parameters['fit_scale_floors'][model_id]:.5f}" if args.stress_floor else ""
        print(f"{model_id}: " + ", ".join(f"{name}={value:.5f}" for name, value in scales.items()) + floor_label)
    print(f"Parameters: {args.parameters_file}")


if __name__ == "__main__":
    main()
