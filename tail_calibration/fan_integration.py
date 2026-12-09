"""Replay the fixed Fan C_1 expert on the original and calibrated C101 paths."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from tail_calibration.tail_calibrator import ABC_ROLLING_METHOD, CALIBRATION_METHOD, TAIL_LEVEL, pinball_loss, scale_around_mean


# Pin the inputs for the single approved development-period window.
ORIGIN = "2016-07-12"
EXPIRY = "2016-08-23"
DEVELOPMENT_END = "2016-12-07"
HORIZON = 30
FAN_PACKAGE = "02_SP500_30D_Legacy_Simpler_300"
INPUT_HASHES = {
    "development_949.csv": "b6040629868b3693026cdf328eccfb286c474f0b75f859c7670e7acae94284e3",
    "origin_133.npz": "d1620bc219f8d399ea1f0ac7b486f552b595a4ed04002d86534ffc9448c40475",
    "origin_071_verification.json": "649b3439207ea013a27f7ab118651267b833c7bb40712d73eb8b093ed908cbbd",
    "origin_071_daily_inputs.csv": "0a297160933e885591605d113549420dca45e2cff22344a4b7df1dd6e5aa9e78",
    f"{FAN_PACKAGE}.zip": "45ba40fc76f490f7e95661823e732903a5f5a1831a76e7e8ad49456722a9dd83",
}


def read_verified(data_dir, filename):
    # Check the file before parsing its contents.
    payload = (data_dir / filename).read_bytes()
    if sha256(payload).hexdigest() != INPUT_HASHES[filename]:
        raise ValueError(f"{filename} does not match the approved origin_071 input.")
    return payload


def load_window(data_dir):
    # Match Fan's 31 trading dates to the approved development history.
    reference = json.loads(read_verified(data_dir, "origin_071_verification.json"))
    archived = list(csv.DictReader(io.StringIO(read_verified(data_dir, "origin_071_daily_inputs.csv").decode())))
    development = list(csv.DictReader(io.StringIO(read_verified(data_dir, "development_949.csv").decode("utf-8-sig"))))
    dates = [row["date"] for row in development]
    start = dates.index(ORIGIN)
    window = development[start:start + HORIZON + 1]
    if (
        (reference["origin"], reference["calibration_last_date"], reference["expiry"]) != (71, ORIGIN, EXPIRY)
        or len(development) != 949 or dates[-1] != DEVELOPMENT_END
        or len(window) != HORIZON + 1 or window[-1]["date"] != EXPIRY
        or [row["date"] for row in archived] != [row["date"] for row in window]
    ):
        raise ValueError("The Fan window must match the approved July 12 to August 23 development dates.")

    # Read C101's paired daily simulations and the single observed return path.
    realized = np.array([float(row["log_return"]) for row in window[1:]])
    with np.load(io.BytesIO(read_verified(data_dir, "origin_133.npz")), allow_pickle=False) as c101:
        paths = c101["paths"]
    if paths.shape != (10_000, HORIZON) or not np.isfinite(paths).all():
        raise ValueError("Expected the 10,000 official C101 paths with 30 daily returns each.")
    return reference, archived, realized, paths


def load_global_scale(parameters_file):
    # Reuse the frozen scale chosen before this contract started.
    parameters = json.loads(parameters_file.read_text(encoding="utf-8-sig"))
    last_fit_outcome = parameters["split"]["last_fit_outcome"]
    scale = float(parameters["models"]["C101"]["global_scale"])
    if (
        parameters["method"] not in (ABC_ROLLING_METHOD, CALIBRATION_METHOD)
        or parameters["tail_level"] != TAIL_LEVEL
        or not last_fit_outcome < ORIGIN or not np.isfinite(scale) or scale <= 0.0
    ):
        raise ValueError("Use the saved C101 rolling calibration fitted before July 12.")
    return scale


def load_fan(data_dir):
    # Import the verified archive and load only the matched checkpoint.
    package_file = data_dir / f"{FAN_PACKAGE}.zip"
    package_bytes = read_verified(data_dir, package_file.name)
    prefix = f"{FAN_PACKAGE}/"
    with ZipFile(io.BytesIO(package_bytes)) as archive:
        protocol = json.loads(archive.read(f"{prefix}protocol.json"))
        checkpoint = archive.read(f"{prefix}weights/origin_071.weights.h5")

    source = f"{package_file.resolve()}/{prefix}source"
    sys.path.insert(0, source)
    try:
        from sec55_sp500 import market, models
    finally:
        sys.path.remove(source)

    if protocol["archive_component"] != "C_1" or protocol["hedge_days"] != models.HEDGE_DAYS.tolist():
        raise ValueError("The archive must contain the original C_1 policy and rebalance schedule.")
    policy = models.CVaRExpert(seed=protocol["seed"])
    policy.initialize()
    with TemporaryDirectory(prefix="fan_071_") as folder:
        weights_file = Path(folder) / "origin_071.weights.h5"
        weights_file.write_bytes(checkpoint)
        policy.load_weights(weights_file)
    return market, models, policy


def compare_paths(data_dir, parameters_file):
    # Move simulated returns toward each day's simulated mean.
    reference, archived, realized, original = load_window(data_dir)
    scale = load_global_scale(parameters_file)
    calibrated = scale_around_mean(original, original.mean(axis=0), scale)
    raw_totals = original.sum(axis=1)
    np.testing.assert_allclose(
        calibrated.sum(axis=1), scale_around_mean(raw_totals, raw_totals.mean(), scale), atol=1e-12, rtol=0,
    )

    # Fix the hedger, GJR starting state, strike, and premium across all paths.
    market, models, policy = load_fan(data_dir)
    gjr, state = reference["garch_parameters"], reference["garch_initial_state"]
    spot_factor = reference["spot"] / 100.0
    premium = reference["premium_index_points"] / spot_factor
    hedge_days = models.HEDGE_DAYS

    def hedge_pnl(prices, sigma):
        # Use Fan's own features and P&L accounting, then restore index-point units.
        features = models.market_data(prices, sigma)["f"]
        holdings = policy(features, training=False).numpy()
        return market.pnl(prices, holdings, premium, 100.0, hedge_days) * spot_factor

    # Rebuild the realized path and check it against Fan's saved replay.
    prices, sigma = market.observed_path(gjr, state, 100.0, realized)
    archived_prices = np.array([[float(row["spot_index_points"]) for row in archived]]) / spot_factor
    archived_sigma = np.array([[float(row["daily_sigma"]) for row in archived]])
    np.testing.assert_allclose(prices, archived_prices, atol=1e-9, rtol=0)
    np.testing.assert_allclose(sigma, archived_sigma, atol=1e-13, rtol=0)
    actual_pnl = float(hedge_pnl(prices, sigma)[0])
    np.testing.assert_allclose(actual_pnl, reference["replayed_pnl_points"], atol=5e-4, rtol=0)

    # Replay the same 10,000 scenarios under both forecast treatments.
    results = []
    for label, paths, path_scale in (("Original", original, 1.0), ("Global calibration", calibrated, scale)):
        daily_inputs = (market.observed_path(gjr, state, 100.0, path) for path in paths)
        spot_paths, sigma_paths = (np.concatenate(batch, axis=0) for batch in zip(*daily_inputs))
        predicted = hedge_pnl(spot_paths, sigma_paths)
        lower, median, upper = np.quantile(predicted, [TAIL_LEVEL, 0.5, 1 - TAIL_LEVEL])
        results.append({
            "scenario": label,
            "paths": len(paths),
            "pnl_index_points": float(median),
            "q05_index_points": float(lower),
            "median_index_points": float(median),
            "q95_index_points": float(upper),
            "realized_index_points": actual_pnl,
            "median_error_points": abs(float(median) - actual_pnl),
            "q05_pinball_loss": float(pinball_loss(lower, actual_pnl)),
            "return_scale": path_scale,
        })

    # Keep the realized P&L as a separate row with no forecast quantiles.
    results.append(dict.fromkeys(results[0], None) | {
        "scenario": "Realized replay",
        "paths": 1,
        "pnl_index_points": actual_pnl,
        "realized_index_points": actual_pnl,
    })
    return reference, scale, results


def save_comparison(results, output_dir):
    # Draw two forecast ranges and a separate point for the realized replay.
    from matplotlib.figure import Figure

    output_dir.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(7.8, 3.8), layout="constrained")
    axis = figure.subplots()
    for row, color, y in zip(results[:-1], ("#64748B", "#0F766E"), (2, 1), strict=True):
        lower, upper = row["q05_index_points"], row["q95_index_points"]
        axis.hlines(y, lower, upper, color=color, linewidth=3)
        axis.vlines([lower, upper], y - 0.06, y + 0.06, color=color, linewidth=1.5)
        median = row["median_index_points"]
        axis.scatter(median, y, color=color, s=58, zorder=3)
        axis.annotate(f"{median:+.2f}", (median, y), xytext=(0, 10), textcoords="offset points", ha="center")
    actual = results[-1]["pnl_index_points"]
    axis.axvline(actual, color="#A55714", ls="--", alpha=0.6)
    axis.scatter(actual, 0, color="#A55714", marker="D", s=64, zorder=3)
    axis.annotate(f"{actual:+.2f}", (actual, 0), xytext=(0, 10), textcoords="offset points", ha="center")
    axis.set_yticks((2, 1, 0), [row["scenario"] for row in results])
    axis.set_ylim(-0.4, 2.5)
    axis.set_xlabel("Terminal hedging P&L (index points)")
    axis.set_title(
        "C101 with Fan 071 | July 12 to August 23, 2016\n"
        f"Median and 5th to 95th percentiles. Calibration scale {results[1]['return_scale']:.5f}.",
        loc="left",
    )
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    figure.savefig(output_dir / "fan_comparison.png", dpi=240)
    figure.savefig(output_dir / "fan_comparison.pdf")

    # Save the exact numbers used in the figure and the replay comparison.
    with (output_dir / "fan_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


def main():
    # Run the fixed window and show both forecasts beside the realized P&L.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fan_origin_071"))
    parser.add_argument("--parameters", type=Path, default=Path("runs/abc_fit_76_rolling/parameters.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/fan_071_abc"))
    args = parser.parse_args()
    try:
        reference, scale, results = compare_paths(args.data_dir, args.parameters)
        save_comparison(results, args.output_dir)
    except (AssertionError, ImportError, KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    actual = results[-1]["pnl_index_points"]
    print(f"Fan C_1 origin_071 | {ORIGIN} to {EXPIRY} | six rebalances | strike 100 normalized")
    print(f"Global scale {scale:.8f} | premium {reference['premium_index_points']:.8f} index points")
    print(f"Realized {actual:.8f} vs Fan replay {reference['replayed_pnl_points']:.8f} index points")
    print("P&L is the median for forecasts and the observed replay for the final row.")
    print(f"{'Scenario':<21}{'Paths':>7}{'P&L':>11}{'5% quantile':>14}{'Pinball loss':>15}")
    for row in results:
        lower = "-" if row["q05_index_points"] is None else f"{row['q05_index_points']:.4f}"
        score = "-" if row["q05_pinball_loss"] is None else f"{row['q05_pinball_loss']:.6f}"
        print(f"{row['scenario']:<21}{row['paths']:>7,}{row['pnl_index_points']:>11.4f}{lower:>14}{score:>15}")
    print(f"Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
