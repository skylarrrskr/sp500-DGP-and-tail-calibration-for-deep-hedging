"""Build a calibration rule for 30-day S&P 500 downside forecasts."""

import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations

import numpy as np


# Match each seed's B, C, and S forecast to the shared A forecast.
SEEDS = (101, 202, 303)
ABC_ROUNDS = {seed: ("A", f"B{seed}", f"C{seed}") for seed in SEEDS}
LEGACY_ROUNDS = {seed: ("A", f"B{seed}", f"C{seed}", f"S{seed}") for seed in SEEDS}
FINAL_ROUNDS = {seed: ("A", f"B{seed}", f"C{seed}", f"S4_30_{seed}") for seed in SEEDS}
FINAL_DATA_FOLDER = "02_Tail_Calibration_Data"
METHODS = ("original", "global", "by_volatility")
TAIL_LEVEL = 0.05
VOLATILITY_PERCENTILE = 0.75
CALIBRATION_METHOD = "rolling_shrinkage"
GUARDED_METHOD = "overlap_guarded_shrinkage"
BALANCED_METHOD = "balanced_rolling_shrinkage"
STRESS_FLOOR_METHOD = "fit_stress_floor"
README_ABC_METHOD = "readme_abc_grid"
ABC_CONTINUOUS_METHOD = "abc_continuous_fit"
ABC_ROLLING_METHOD = "abc_rolling_shrinkage"
README_SCALE_GRID = (0.8, 1.0, 1.2, 1.5)
MIN_COMPLETED_OUTCOMES = round(1 / TAIL_LEVEL)

# Keep the evaluation start selected for the earlier handoff.
FIRST_EVALUATION_DATE = np.datetime64("2016-07-11", "D")
DATE_FIELDS = (
    "origin_dates",
    "information_cutoff_dates",
    "target_start_dates",
    "target_end_dates",
)


@dataclass(frozen=True)
class TailCalibrator:
    # Store one model's fixed global, ordinary, and high-volatility scales.
    global_scale: float
    ordinary_scale: float
    high_scale: float

    def predict(self, mean, lower_tail, high):
        # Return the original, global, and volatility-based quantiles.
        grouped_scale = np.where(high, self.high_scale, self.ordinary_scale)
        grouped = scale_around_mean(lower_tail, mean, grouped_scale)
        return {
            "original": lower_tail,
            "global": lower_tail if self.global_scale == 1.0 else scale_around_mean(lower_tail, mean, self.global_scale),
            "by_volatility": np.where(grouped_scale == 1.0, lower_tail, grouped),
        }


@dataclass(frozen=True)
class RollingWeights:
    global_weight: float
    group_weight: float
    ordinary_dates: int
    high_dates: int


@dataclass(frozen=True)
class RollingForecasts:
    dates: np.ndarray
    high: np.ndarray
    group_shares: np.ndarray
    global_quantiles: np.ndarray
    group_quantiles: np.ndarray


def scale_around_mean(values, mean, scale):
    # Scale the distance from the forecast mean.
    return mean + scale * (values - mean)


def model_ids(rounds):
    return tuple(dict.fromkeys(model for models in rounds.values() for model in models))


def model_weights(rounds):
    return tuple(sum(model in models for models in rounds.values()) for model in model_ids(rounds))


def forecast_files(directory):
    # Match the delivery layout and read the checksum manifest when present.
    if not directory.is_dir():
        raise FileNotFoundError(f"Forecast folder not found: {directory}")
    root = directory.parent if directory.name == FINAL_DATA_FOLDER else directory
    final_data = root / FINAL_DATA_FOLDER
    manifest = root / "07_Manifests" / "delivery_manifest.csv"
    if directory.name == FINAL_DATA_FOLDER or final_data.is_dir() or manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            checksums = {row["relative_path"]: row["sha256"] for row in csv.DictReader(stream)}
        return final_data, checksums
    return directory, None


def open_forecasts(directory, *, abc_only=False):
    data_dir, checksums = forecast_files(directory)
    rounds = FINAL_ROUNDS if checksums is not None else LEGACY_ROUNDS
    if abc_only:
        rounds = ABC_ROUNDS
    return rounds, load_aligned_forecasts(data_dir, rounds, checksums)


def open_forecast_archive(directory, model_id, checksums):
    # Verify the archive before reading any arrays.
    path = directory / f"{model_id}.npz"
    if checksums is not None:
        relative_path = f"{FINAL_DATA_FOLDER}/{path.name}"
        expected_hash = checksums.get(relative_path)
        if expected_hash is None:
            raise ValueError(f"Missing manifest entry for {relative_path}.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"SHA-256 mismatch for {path}. Check that the download is complete.")
    return np.load(path, allow_pickle=False)


def forecast_arrays(data, model_id):
    # Read the paths and verify their market observations and dates.
    if data["model_id"].item() != model_id:
        raise ValueError(f"{model_id} has the wrong archive model ID.")
    simulated = data["simulated_returns_30d"]
    shared = {name: data[name].astype("datetime64[D]") for name in DATE_FIELDS}
    actual = data["realized_returns_30d"]
    volatility = data["historical_volatility_20d"]
    shared["realized_returns_30d"] = actual
    shared["historical_volatility_20d"] = volatility
    if simulated.ndim != 2 or simulated.shape[0] == 0 or simulated.shape[1] < 2:
        raise ValueError(f"{model_id} needs at least one forecast date and two paths per date.")
    if any(values.shape != (simulated.shape[0],) for values in shared.values()):
        raise ValueError(f"{model_id} needs one value per forecast date in each shared field.")
    if not all(np.isfinite(values).all() for values in (simulated, actual, volatility)):
        raise ValueError(f"{model_id} contains missing or non-finite returns or volatility.")
    if np.any(volatility < 0):
        raise ValueError(f"{model_id} contains negative historical volatility.")

    dates, cutoff, start, end = (shared[name] for name in DATE_FIELDS)
    if (
        any(np.isnat(values).any() for values in (dates, cutoff, start, end))
        or not (dates[1:] > dates[:-1]).all()
        or not (cutoff == dates).all()
        or not (start > cutoff).all()
        or not (end >= start).all()
    ):
        raise ValueError(f"{model_id} needs ordered forecast dates and valid target windows.")
    return shared, simulated


def load_forecasts(directory, model_id, checksums=None):
    # Reduce each forecast to its mean and lower quantile.
    with open_forecast_archive(directory, model_id, checksums) as data:
        shared, simulated = forecast_arrays(data, model_id)
    mean = simulated.mean(axis=1)
    lower_tail = np.quantile(simulated, TAIL_LEVEL, axis=1)
    return shared, mean, lower_tail, simulated.shape[1]


def component_scaled_quantiles(mixed, parents, counts, scales):
    # Match existing paths without resampling, then scale around each component mean.
    adjusted = np.empty_like(mixed)
    for date, paths in enumerate(mixed):
        matches = np.zeros(paths.size, dtype=int)
        for parent, count, scale in zip(parents, counts[date], scales, strict=True):
            if count == 0:
                continue
            members = np.isin(paths, parent[date])
            if members.sum() != count:
                raise ValueError(f"S component membership differs from the recorded count at row {date}.")
            matches += members
            center = paths[members].mean()
            adjusted[date, members] = scale_around_mean(paths[members], center, scale)
        if not np.all(matches == 1):
            raise ValueError(f"Every S path must match exactly one active component at row {date}.")
    return np.quantile(adjusted, TAIL_LEVEL, axis=1)


def load_aligned_forecasts(directory, rounds, checksums=None):
    # Check that each forecast is scored against the same market outcomes.
    reference = None
    for model_id in model_ids(rounds):
        shared, mean, lower_tail, n_paths = load_forecasts(directory, model_id, checksums)
        if reference is None:
            reference = shared
        elif any(not np.array_equal(values, shared[name]) for name, values in reference.items()):
            raise ValueError(f"{model_id} in {directory} does not match the shared dates and outcomes.")
        yield model_id, shared, mean, lower_tail, n_paths


def split_dates(shared, *, fit_window=None):
    # Fit only on forecasts whose 30-day outcomes are known by the first evaluation close.
    origins = shared["origin_dates"]
    target_end = shared["target_end_dates"]
    if FIRST_EVALUATION_DATE not in origins:
        raise ValueError(f"Missing first evaluation date {FIRST_EVALUATION_DATE}.")
    earlier = origins < FIRST_EVALUATION_DATE
    fit = earlier & (target_end <= FIRST_EVALUATION_DATE)
    skipped = earlier & ~fit
    evaluation = ~earlier
    if not fit.any():
        raise ValueError("No completed outcomes are available for fitting.")
    if fit_window is not None:
        eligible = np.flatnonzero(fit)
        if not 1 <= fit_window <= len(eligible):
            raise ValueError(f"Fit window must be between 1 and {len(eligible)} eligible dates.")
        fit[eligible[:-fit_window]] = False
    return fit, skipped, evaluation


def describe_split(shared, fit, skipped, evaluation):
    # Record the exact date split so the evaluator can check the saved parameters.
    origins = shared["origin_dates"]
    summary = {}
    parts = {"fit": fit, "skipped": skipped, "evaluation": evaluation}
    unused = ~(fit | skipped | evaluation)
    if unused.any():
        parts["unused"] = unused
    for name, mask in parts.items():
        dates = origins[mask]
        summary[name] = {
            "count": len(dates),
            "first_origin": str(dates[0]) if len(dates) else None,
            "last_origin": str(dates[-1]) if len(dates) else None,
        }
    summary["last_fit_outcome"] = str(shared["target_end_dates"][fit].max())
    return summary


def pinball_loss(predicted, actual):
    # Score a lower-tail quantile. Lower loss is better.
    error = actual - predicted
    return np.maximum(TAIL_LEVEL * error, (TAIL_LEVEL - 1) * error)


def best_multiplier(base, change, actual, *, upper_bound=None, model_weights=None):
    # Pinball loss can change slope only where a forecast meets its outcome.
    active = change != 0.0
    residuals = actual - base
    crossings = residuals[active] / change[active]
    candidates = crossings[crossings > 0.0]
    if upper_bound is not None:
        candidates = np.r_[candidates[candidates < upper_bound], upper_bound]
    candidates = np.unique(np.r_[0.0, candidates])
    forecasts = base[..., None] + change[..., None] * candidates
    losses = pinball_loss(forecasts, actual[..., None]).mean(axis=-2)
    if model_weights is not None:
        losses = np.average(losses, weights=model_weights, axis=0)
    return float(candidates[losses.argmin()])


def fit_scale(mean, lower_tail, actual):
    # Fit the factor that scales the distance from the mean to the lower tail.
    return best_multiplier(mean, lower_tail - mean, actual)


def fit_readme_grid(mean, lower_tail, actual, high):
    # Fit each scale on the original grid using only its fit dates.
    scales = np.array(README_SCALE_GRID)
    forecasts = scale_around_mean(lower_tail[:, None], mean[:, None], scales)
    losses = pinball_loss(forecasts, actual[:, None])
    global_scale = float(scales[losses.mean(axis=0).argmin()])
    ordinary = ~high
    ordinary_scale = float(scales[losses[ordinary].mean(axis=0).argmin()]) if ordinary.any() else global_scale
    high_scale = float(scales[losses[high].mean(axis=0).argmin()]) if high.any() else global_scale
    return TailCalibrator(global_scale, ordinary_scale, high_scale)


def fit_model_scales(means, lower_tails, actual, mask):
    # Fit each series on the same set of dates.
    return np.array([
        fit_scale(mean[mask], lower_tail[mask], actual[mask])
        for mean, lower_tail in zip(means, lower_tails, strict=True)
    ])


def rolling_forecasts(shared, means, lower_tails, fit):
    # Refit at each origin using only 30-day outcomes known at that close.
    origins = shared["origin_dates"]
    ends = shared["target_end_dates"]
    actual = shared["realized_returns_30d"]
    volatility = shared["historical_volatility_20d"]
    dates, high_dates, group_shares = [], [], []
    global_forecasts, group_forecasts = [], []
    for index in np.flatnonzero(fit):
        earlier = fit & (origins < origins[index]) & (ends <= origins[index])
        completed = int(earlier.sum())
        if completed < MIN_COMPLETED_OUTCOMES:
            continue
        cutoff = np.quantile(volatility[earlier], VOLATILITY_PERCENTILE)
        high = volatility > cutoff
        same_group = earlier & (high == high[index])
        if not same_group.any():
            continue

        center = means[:, index]
        distance = lower_tails[:, index] - center
        raw_global = fit_model_scales(means, lower_tails, actual, earlier)
        raw_group = fit_model_scales(means, lower_tails, actual, same_group)
        dates.append(index)
        high_dates.append(bool(high[index]))
        group_shares.append(same_group.sum() / completed)
        global_forecasts.append(center + raw_global * distance)
        group_forecasts.append(center + raw_group * distance)

    return RollingForecasts(
        dates=np.asarray(dates, dtype=int),
        high=np.asarray(high_dates, dtype=bool),
        group_shares=np.asarray(group_shares),
        global_quantiles=np.stack(global_forecasts, axis=1) if dates else lower_tails[:, :0],
        group_quantiles=np.stack(group_forecasts, axis=1) if dates else lower_tails[:, :0],
    )


def fit_rolling_weights(shared, means, lower_tails, fit, rounds, *, balance_seeds=False):
    # Select adjustment weights using predictions inside the fitting period.
    rolling = rolling_forecasts(shared, means, lower_tails, fit)
    dates, high_dates = rolling.dates, rolling.high
    if not dates.size:
        return RollingWeights(0.0, 0.0, 0, 0), dates, high_dates
    actual = shared["realized_returns_30d"][dates]
    original = lower_tails[:, dates]
    global_change = rolling.global_quantiles - original
    weights = model_weights(rounds)
    if balance_seeds:
        global_weight, _ = balanced_strength(original, global_change, actual)
    else:
        global_weight = best_multiplier(
            original, global_change, actual, upper_bound=1.0, model_weights=weights
        )

    # Allow a group adjustment only when both groups can be checked.
    n_high = int(high_dates.sum())
    n_ordinary = len(dates) - n_high
    group_weight = 0.0
    if n_high and n_ordinary:
        global_prediction = original + global_weight * global_change
        group_change = rolling.group_shares * (rolling.group_quantiles - global_prediction)
        if balance_seeds and np.all(forecast_losses(global_prediction, group_change, actual, np.array([0.0])) > 0):
            group_weight, _ = balanced_strength(global_prediction, group_change, actual)
        elif not balance_seeds:
            group_weight = best_multiplier(
                global_prediction, group_change, actual, upper_bound=1.0, model_weights=weights
            )
    return RollingWeights(global_weight, group_weight, n_ordinary, n_high), dates, high_dates


def forecast_losses(original, adjustment, actual, strengths):
    # Keep each forecast's mean loss across its own dates.
    predicted = original[..., None] + adjustment[..., None] * strengths
    return pinball_loss(predicted, actual[:, None]).mean(axis=1)


def balanced_strength(original, adjustment, actual):
    # The worst relative loss can change slope where outcomes or forecast scores cross.
    active = adjustment != 0.0
    crossings = (actual - original)[active] / adjustment[active]
    knots = np.unique(np.r_[0.0, crossings[(crossings > 0.0) & (crossings < 1.0)], 1.0])
    losses = forecast_losses(original, adjustment, actual, knots)
    baseline = losses[:, 0]
    if np.any(baseline <= 0.0):
        raise ValueError("Relative score improvement needs a positive original loss for each forecast.")
    ratios = losses / baseline[:, None]
    candidates = [knots]
    for left, right in combinations(ratios, 2):
        difference = left - right
        segments = np.flatnonzero(difference[:-1] * difference[1:] < 0.0)
        fraction = difference[segments] / (difference[segments] - difference[segments + 1])
        candidates.append(knots[segments] + fraction * (knots[segments + 1] - knots[segments]))
    strengths = np.unique(np.concatenate(candidates))
    losses = forecast_losses(original, adjustment, actual, strengths)
    worst_ratio = (losses / baseline[:, None]).max(axis=0)
    best = np.flatnonzero(np.isclose(worst_ratio, worst_ratio.min(), rtol=0, atol=1e-12))[0]
    return float(strengths[best]), baseline


def overlap_support(shared, dates, high):
    # Count disjoint return windows, then discount the adjustment on sparse validation.
    groups = {"all": dates, "ordinary": dates[~high], "high": dates[high]}
    result = {}
    for group, indices in groups.items():
        starts = shared["target_start_dates"][indices]
        ends = shared["target_end_dates"][indices]
        last_end = None
        count = 0
        for index in np.argsort(ends, kind="stable"):
            if last_end is None or starts[index] > last_end:
                count += 1
                last_end = ends[index]
        result[group] = {
            "non_overlapping_windows": count,
            "adjustment_fraction": count / (count + MIN_COMPLETED_OUTCOMES),
        }
    return result


def guard_scales(calibrated, support):
    # Shrink each adjustment toward the original forecast scale of one.
    return TailCalibrator(
        global_scale=scale_around_mean(calibrated.global_scale, 1.0, support["all"]["adjustment_fraction"]),
        ordinary_scale=scale_around_mean(calibrated.ordinary_scale, 1.0, support["ordinary"]["adjustment_fraction"]),
        high_scale=scale_around_mean(calibrated.high_scale, 1.0, support["high"]["adjustment_fraction"]),
    )


def fit_coverage_floor(mean, lower_tail, actual):
    # Keep enough spread to cover the largest downside miss in the fitting period.
    spread = mean - lower_tail
    if np.any(spread <= 0.0):
        raise ValueError("A coverage floor needs each original lower-tail quantile below its mean.")
    return float(max(0.0, np.max((mean - actual) / spread)))


def fit_raw_calibrator(mean, lower_tail, actual, high):
    # Fit one nonnegative scale for all dates and one per volatility group.
    ordinary = ~high
    raw_global = fit_scale(mean, lower_tail, actual)
    raw_ordinary = fit_scale(mean[ordinary], lower_tail[ordinary], actual[ordinary]) if ordinary.any() else raw_global
    raw_high = fit_scale(mean[high], lower_tail[high], actual[high]) if high.any() else raw_global
    return TailCalibrator(raw_global, raw_ordinary, raw_high)


def fit_calibrator(mean, lower_tail, actual, high, weights):
    # Apply the rolling weights to the directly fitted scales.
    raw = fit_raw_calibrator(mean, lower_tail, actual, high)
    ordinary = ~high
    global_scale = 1.0 + weights.global_weight * (raw.global_scale - 1.0)
    ordinary_weight = weights.group_weight * float(ordinary.mean())
    high_weight = weights.group_weight * float(high.mean())
    calibrated = TailCalibrator(
        global_scale=global_scale,
        ordinary_scale=global_scale + ordinary_weight * (raw.ordinary_scale - global_scale),
        high_scale=global_scale + high_weight * (raw.high_scale - global_scale),
    )
    return raw, calibrated
