"""Compare the three seed rounds on later dates in the development period."""

import argparse
import csv
from dataclasses import astuple, dataclass
import json
from pathlib import Path

import numpy as np

from tail_calibration.tail_calibrator import (
    ABC_CONTINUOUS_METHOD,
    ABC_ROLLING_METHOD,
    BALANCED_METHOD,
    CALIBRATION_METHOD,
    FINAL_ROUNDS,
    GUARDED_METHOD,
    METHODS,
    README_ABC_METHOD,
    STRESS_FLOOR_METHOD,
    TAIL_LEVEL,
    TailCalibrator,
    component_scaled_quantiles,
    describe_split,
    forecast_arrays,
    forecast_files,
    forecast_losses,
    model_ids,
    open_forecasts,
    open_forecast_archive,
    pinball_loss,
    rolling_forecasts,
    scale_around_mean,
    split_dates,
)


PLOT_STYLES = (
    ("Original", "#637790", "o"),
    ("Global scaling", "#117A78", "s"),
    ("Volatility-based scaling", "#C77D28", "D"),
)
ABCS_PLOT_STYLES = (
    ("Original", "#637790", "o"),
    ("Fixed calibration", "#117A78", "s"),
    ("Grouped calibration", "#AC651D", "D"),
)


@dataclass(frozen=True)
class EvaluationForecast:
    market: dict[str, np.ndarray]
    quantiles: dict[str, np.ndarray]


def score_model(predictions, actual, high):
    # Score each method overall and by volatility group.
    groups = {"all": np.ones(len(actual), dtype=bool), "ordinary": ~high, "high": high}
    scores = {}
    for group, mask in groups.items():
        count = int(mask.sum())
        if count == 0:
            continue
        observed = actual[mask]
        scores[group] = {}
        for method, values in predictions.items():
            predicted = values[mask]
            loss = float(pinball_loss(predicted, observed).mean())
            breaches = int((observed < predicted).sum())
            scores[group][method] = count, loss, breaches
    return scores


def evaluate(data_dir, parameters, *, tradeoff_dir=None, evaluation_forecasts=None):
    # Use the saved cutoff and scales on the later dates only.
    method = parameters.get("method")
    if method not in (CALIBRATION_METHOD, GUARDED_METHOD, BALANCED_METHOD, STRESS_FLOOR_METHOD,
                      README_ABC_METHOD, ABC_CONTINUOUS_METHOD, ABC_ROLLING_METHOD):
        raise ValueError("Run fit_tail_calibrator to create a supported parameter file.")
    direct_abc = method in (README_ABC_METHOD, ABC_CONTINUOUS_METHOD)
    abc_only = direct_abc or method == ABC_ROLLING_METHOD
    if direct_abc and tradeoff_dir is not None:
        raise ValueError("Use --scores-csv for direct ABC fits. --tradeoff-dir requires a rolling fit.")
    cutoff = parameters["volatility_cutoff"]
    if parameters["tail_level"] != TAIL_LEVEL or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("Expected a valid cutoff and a parameter file fitted at the 5% tail level.")
    rounds, forecasts = open_forecasts(data_dir, abc_only=abc_only)
    if set(parameters["models"]) != set(model_ids(rounds)):
        raise ValueError("Use parameters fitted for this delivery and all three seed rounds.")
    scores = {}
    paths = {}
    means, lower_tails = [], []
    for model_id, shared, mean, lower_tail, n_paths in forecasts:
        if not scores:
            fit, skipped, test = split_dates(shared, fit_window=parameters.get("fit_window"))
            if describe_split(shared, fit, skipped, test) != parameters["split"]:
                raise ValueError("The data split differs from the one used to fit these parameters.")
            dates = shared["origin_dates"][test]
            high = shared["historical_volatility_20d"][test] > cutoff

        calibrator = TailCalibrator(**parameters["models"][model_id])
        if any(not np.isfinite(scale) or scale < 0.0 for scale in astuple(calibrator)):
            raise ValueError(f"{model_id} needs finite, nonnegative scales.")
        predicted = calibrator.predict(mean[test], lower_tail[test], high)
        scores[model_id] = score_model(predicted, shared["realized_returns_30d"][test], high)
        paths[model_id] = n_paths
        if evaluation_forecasts is not None:
            evaluation_forecasts[model_id] = EvaluationForecast({key: values[test] for key, values in shared.items()}, predicted)
        if tradeoff_dir is not None:
            means.append(mean)
            lower_tails.append(lower_tail)
    print(f"Development-period evaluation: {dates[0]} to {dates[-1]}")
    print(f"Volatility cutoff: {cutoff:.6%}. Evaluation dates: {(~high).sum()} ordinary, {high.sum()} high.")
    if tradeoff_dir is not None:
        save_tradeoff_report(shared, np.stack(means), np.stack(lower_tails), fit, rounds, parameters, scores, tradeoff_dir)
    return scores, paths, rounds


def evaluate_s_components(data_dir, fixed_parameters, abc_parameters, *, evaluation_forecasts=None):
    # Compare S on the same paths using scales fixed before evaluation.
    directory, checksums = forecast_files(data_dir)
    if checksums is None or abc_parameters.get("method") != ABC_ROLLING_METHOD:
        raise ValueError("Use the final delivery and the saved ABC rolling parameters for S component calibration.")
    if fixed_parameters["tail_level"] != TAIL_LEVEL or abc_parameters["tail_level"] != TAIL_LEVEL:
        raise ValueError("Both parameter files must use the 5% tail level.")
    cutoff = fixed_parameters["volatility_cutoff"]
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("S needs a finite, nonnegative volatility cutoff.")

    scores, paths, rounds = {}, {}, {}
    reference = None
    for seed, models in FINAL_ROUNDS.items():
        *components, model = models
        with open_forecast_archive(directory, model, checksums) as data:
            shared, simulated = forecast_arrays(data, model)
            counts = data["allocated_path_counts"]
            if data["candidate_ids"].tolist() != components:
                raise ValueError(f"{model} component IDs must match its A, B and C round.")
        if reference is None:
            reference = shared
        elif any(not np.array_equal(values, shared[name]) for name, values in reference.items()):
            raise ValueError(f"{model} does not match the shared dates and outcomes.")
        n_paths = simulated.shape[1]
        if counts.shape != (len(simulated), len(components)) or not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f"{model} needs integer component counts for every forecast date.")
        if np.any(counts < 0) or np.any(counts.sum(axis=1) != n_paths):
            raise ValueError(f"{model} component counts must add up to the number of paths.")

        fit, gap, test = split_dates(shared)
        split = describe_split(shared, fit, gap, test)
        if fixed_parameters["split"] != split or abc_parameters["split"]["evaluation"] != split["evaluation"]:
            raise ValueError("The parameter files and S must use the same evaluation period.")
        if abc_parameters["split"]["last_fit_outcome"] > split["evaluation"]["first_origin"]:
            raise ValueError("ABC calibration must be fixed by the first S evaluation date.")

        parent_paths = []
        for component in components:
            with open_forecast_archive(directory, component, checksums) as data:
                parent_shared, draws = forecast_arrays(data, component)
            if any(not np.array_equal(values, parent_shared[name]) for name, values in shared.items()):
                raise ValueError(f"{component} dates or outcomes do not align with {model}.")
            parent_paths.append(draws[test])
        scales = np.array([abc_parameters["models"][name]["global_scale"] for name in components])
        fixed_scale = fixed_parameters["models"][model]["global_scale"]
        if not np.isfinite(fixed_scale) or fixed_scale < 0 or not np.isfinite(scales).all() or (scales < 0).any():
            raise ValueError(f"{model} needs finite, nonnegative scales.")

        # Average only Fit composition for the fixed component-scale control.
        average_scale = float((counts[fit].mean(axis=0) / n_paths) @ scales)
        test_paths = simulated[test]
        mean = test_paths.mean(axis=1)
        raw = np.quantile(test_paths, TAIL_LEVEL, axis=1)
        predictions = {
            "original": raw,
            "fixed_s": scale_around_mean(raw, mean, fixed_scale),
            "fixed_mix": scale_around_mean(raw, mean, average_scale),
            "by_component": component_scaled_quantiles(test_paths, parent_paths, counts[test], scales),
        }
        actual = shared["realized_returns_30d"][test]
        high = shared["historical_volatility_20d"][test] > cutoff
        scores[model] = score_model(predictions, actual, high)
        paths[model] = n_paths
        rounds[seed] = (model,)
        if evaluation_forecasts is not None:
            evaluation_forecasts[model] = EvaluationForecast({key: values[test] for key, values in shared.items()}, predictions)
        pure_dates = int(np.count_nonzero(counts[test].max(axis=1) == n_paths))
        print(f"Seed {seed}: fixed S scale {fixed_scale:.5f}; fixed component average {average_scale:.5f}; "
              f"{pure_dates}/{test.sum()} evaluation dates use one component.")
    return scores, paths, rounds


def print_model_comparison(scores, paths, rounds):
    # Compare matched forecasts within each seed round.
    print("\n1. Compare calibration methods in each seed round")
    for seed, models in rounds.items():
        print(f"\nSeed {seed}")
        print("Model        Paths    Group      Method          Dates     Pinball   Breaches     Rate")
        for model_id in models:
            for group, methods in scores[model_id].items():
                for method, (count, loss, breaches) in methods.items():
                    print(
                        f"{model_id:11} {paths[model_id]:7,}  {group:10} {method:14} {count:5} "
                        f"{loss:11.8f} {breaches:4}/{count:<4} {breaches / count:8.2%}"
                    )


def print_model_ranking(scores, rounds):
    # Rank the forecasts within the same seed and scoring method.
    print("\n2. Rank forecasts within each seed (lower pinball is better)")
    print("Seed  Group      Method          Rank   Model      Pinball")
    for seed, models in rounds.items():
        for group in ("all", "high"):
            if group not in scores["A"]:
                continue
            for method in METHODS:
                losses = {model: scores[model][group][method][1] for model in models}
                rank = 1
                previous_loss = np.inf
                for position, model in enumerate(sorted(losses, key=losses.get), start=1):
                    loss = losses[model]
                    if not np.isclose(loss, previous_loss, rtol=1e-9, atol=1e-12):
                        rank = position
                        previous_loss = loss
                    print(f"{seed:4}  {group:10} {method:14} {rank:5} {model:>11} {loss:12.8f}")


def plot_seed_comparison(scores, rounds, *, breaches=False, overlap_guard=False, abcs=False):
    # Keep the same seeds, model order, and scale across panels.
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    values = {}
    for model in model_ids(rounds):
        values[model] = []
        for method in METHODS:
            count, loss, hits = scores[model]["all"][method]
            values[model].append(hits / count if breaches else 1000 * loss)
    maximum = max(max(series) for series in values.values())
    count = scores["A"]["all"]["original"][0]
    styles = ABCS_PLOT_STYLES if abcs else PLOT_STYLES
    fig = Figure(figsize=(12, 4.5))
    axes = fig.subplots(1, len(rounds), sharey=True)
    fig.subplots_adjust(left=0.083, right=0.98, top=0.70, bottom=0.22, wspace=0.18)
    for ax, (seed, models) in zip(axes, rounds.items(), strict=True):
        # The 5% line gives a reference for observed breach rates.
        if breaches:
            ax.axhline(TAIL_LEVEL, color="#455D70", linestyle="--", linewidth=1.1, label="Nominal 5% rate")
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(-0.007, max(0.075 if abcs else 0.10, maximum * 1.15))
        else:
            ax.set_ylim(0, maximum * 1.13 if maximum else 1.0)
        positions = np.arange(len(models))
        for column, (label, color, marker) in enumerate(styles):
            offsets = positions + (column - 1) * (0.18 if breaches else 0.23)
            heights = [values[model][column] for model in models]
            if breaches:
                ax.scatter(offsets, heights, color=color, marker=marker, s=34, label=label, zorder=3)
            else:
                ax.bar(offsets, heights, width=0.21, color=color, label=label)
        ax.set_title(f"Seed {seed}", loc="left", fontweight="bold", color="#1D2B36", pad=11)
        labels = [model.replace(f"S4_30_{seed}", "S4-30") for model in models]
        ax.set_xticks(positions, labels)
        ax.set_xlim(-0.45, len(models) - 0.55)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E7EB", linewidth=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B4C0CC")
        ax.tick_params(axis="both", length=0, colors="#34475A", pad=7)

    if breaches:
        title = "Breaches of the 5% downside forecast"
        ylabel = "Observed breach rate"
        subtitle = f"{count} shared evaluation dates. A breach occurs when the realized return falls below the forecast."
    else:
        title = "30-day S&P 500 downside forecasts"
        ylabel = r"5% pinball loss ($\times 10^{-3}$)"
        subtitle = f"{count} shared evaluation dates. Lower scores are better."
    axes[0].set_ylabel(ylabel, color="#34475A")
    fig.text(0.083, 0.94, title, fontsize=18, weight="bold", color="#1D2B36")
    fig.text(0.083, 0.875, subtitle, color="#34475A")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.073, 0.835), ncol=len(labels), frameon=False)
    note = "A is the same baseline in all three rounds."
    if abcs:
        note += " Grouping uses volatility for A–C and path source for S."
    if overlap_guard:
        note += " Adjustments are reduced when validation windows overlap."
    if all(series[1] == series[2] for series in values.values()):
        note += " Global and volatility-based results are equal in this run."
    fig.text(0.083, 0.075, note, fontsize=9, color="#455D70")
    return fig


def plot_abcs_forecasts(seed, models, forecasts, limits):
    # Plot all four forecasts against the realized return on the same dates.
    from matplotlib.dates import DateFormatter, MonthLocator
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    first = forecasts[models[0]].market
    dates = first["origin_dates"]
    actual = first["realized_returns_30d"]
    figure = Figure(figsize=(11.6, 6.7))
    axes = figure.subplots(2, 2, sharex=True, sharey=True).flat
    figure.subplots_adjust(left=0.09, right=0.974, bottom=0.16, top=0.79, hspace=0.30, wspace=0.14)
    styles = ("--", "-", (0, (2, 1)))
    actual_color = "#243342"
    for ax, model in zip(axes, models, strict=True):
        quantiles = forecasts[model].quantiles
        same_curve = np.array_equal(quantiles["global"], quantiles["by_volatility"])
        ax.plot(dates, actual, color=actual_color, lw=1.2, zorder=5)
        for method, (_, color, _), linestyle in zip(METHODS, ABCS_PLOT_STYLES, styles, strict=True):
            if same_curve and method == "by_volatility":
                continue
            ax.plot(dates, quantiles[method], color=color, linestyle=linestyle, lw=1.6)
        title = model.replace(f"S4_30_{seed}", f"S4-30 ({seed})")
        if same_curve:
            title += "  ·  Fixed and grouped coincide"
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color="#243342")
        ax.set_xlim(dates[0] - np.timedelta64(1, "D"), dates[-1] + np.timedelta64(1, "D"))
        ax.set_ylim(*limits)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MonthLocator(bymonthday=15))
        ax.xaxis.set_major_formatter(DateFormatter("%b %d"))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B4C0CC")
        ax.tick_params(axis="both", length=0, pad=6, labelcolor="#344857")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E7EB", linewidth=0.8)

    figure.supylabel("30-day cumulative log return", x=0.028, fontsize=10)
    figure.supxlabel("Forecast date (2016)", y=0.087, fontsize=10)
    figure.text(0.09, 0.947, f"30-day downside forecasts · Seed {seed}", fontsize=19, weight="bold", color="#1D2B36")
    figure.text(0.09, 0.9, "Realized returns and predicted 5% quantiles on the same evaluation dates.",
                fontsize=10, color="#34475A")
    handles = [Line2D([], [], color=actual_color, lw=1.2, label="Realized return")]
    handles.extend(Line2D([], [], color=color, linestyle=style, lw=1.6, label=label)
                   for (label, color, _), style in zip(ABCS_PLOT_STYLES, styles, strict=True))
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.885), ncol=4, frameon=False)
    figure.text(0.09, 0.043, "Grouped calibration uses volatility for A–C and path source for S.",
                fontsize=9, color="#455D70")
    return figure


def save_abcs_report(abc_data, abc_parameters, s_data, s_parameters, output_dir):
    # Reuse both evaluators and require the same dates and outcomes for the plots.
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages

    forecasts = {}
    scores, _, abc_rounds = evaluate(abc_data, abc_parameters, evaluation_forecasts=forecasts)
    s_scores, _, s_rounds = evaluate_s_components(s_data, s_parameters, abc_parameters, evaluation_forecasts=forecasts)
    rounds = {seed: models + s_rounds[seed] for seed, models in abc_rounds.items()}
    for (model,) in s_rounds.values():
        original = forecasts[model]
        s_modes = ("original", "fixed_mix", "by_component")
        quantiles = {method: original.quantiles[source] for method, source in zip(METHODS, s_modes, strict=True)}
        forecasts[model] = EvaluationForecast(original.market, quantiles)
        scores[model] = {"all": {method: s_scores[model]["all"][source]
                                 for method, source in zip(METHODS, s_modes, strict=True)}}

    reference = forecasts["A"].market
    for model, forecast in forecasts.items():
        if any(not np.array_equal(values, forecast.market[name]) for name, values in reference.items()):
            raise ValueError(f"{model} does not match the evaluation dates and observations used for A.")

    # Use one vertical scale so differences are comparable across all report pages.
    series = [values for forecast in forecasts.values() for values in forecast.quantiles.values()]
    series.append(reference["realized_returns_30d"])
    lo = min(values.min() for values in series)
    hi = max(values.max() for values in series)
    margin = max(0.002, 0.04 * (hi - lo))
    limits = (lo - margin, hi + margin)

    output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        plot_seed_comparison(scores, rounds, abcs=True).savefig(output_dir / "01_pinball_by_seed.pdf")
        plot_seed_comparison(scores, rounds, breaches=True, abcs=True).savefig(output_dir / "02_breaches_by_seed.pdf")
        with PdfPages(output_dir / "03_downside_forecasts_by_seed.pdf") as pdf:
            for seed, models in rounds.items():
                pdf.savefig(plot_abcs_forecasts(seed, models, forecasts, limits))


def plot_volatility_coverage(scores, parameters):
    # Show why the group adjustment could not be validated in this run.
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fit = parameters["fit_groups"]
    rolling = parameters.get("rolling_validation")
    evaluation = scores["A"]
    stage_counts = {"Fitting": (fit["ordinary"], fit["high"])}
    if rolling is not None:
        stage_counts["Rolling validation"] = (rolling["ordinary_dates"], rolling["high_dates"])
    stage_counts["Evaluation"] = tuple(
        evaluation[group]["original"][0] if group in evaluation else 0 for group in ("ordinary", "high")
    )
    periods = list(stage_counts)
    counts = np.array(list(stage_counts.values()))
    fig = Figure(figsize=(8.6, 3.65))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.23, right=0.96, top=0.70, bottom=0.24)
    positions = np.arange(len(periods))
    left = np.zeros(len(periods))
    for column, (label, color) in enumerate((("Ordinary volatility", "#637790"), ("High volatility", "#C77D28"))):
        widths = counts[:, column]
        ax.barh(positions, widths, left=left, height=0.52, color=color, label=label)
        for row, width in enumerate(widths):
            if width:
                text_color = "white" if column == 0 else "#1D2B36"
                ax.text(left[row] + width / 2, row, str(width), ha="center", va="center", color=text_color)
        left += widths
    for row in np.flatnonzero(counts[:, 1] == 0):
        ax.text(left[row] + 1.2, row, "0 high", va="center", color="#34475A")
    ax.set_yticks(positions, periods)
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.15)
    ax.set_xlabel("Forecast dates", color="#34475A")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#B4C0CC")
    ax.tick_params(axis="both", length=0, colors="#34475A", pad=8)
    ax.grid(axis="x", color="#E1E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(0.23, 0.92, "Volatility groups by experiment stage", fontsize=15, weight="bold", color="#1D2B36")
    fig.legend(loc="upper left", bbox_to_anchor=(0.22, 0.858), ncol=2, frameon=False)
    if rolling is not None:
        fig.text(0.23, 0.056, "Rolling validation uses a subset of the fitting dates.", fontsize=9, color="#455D70")
    return fig


def save_report_figures(scores, rounds, parameters, output_dir):
    # Save vector figures for the report and PNG copies for review.
    from matplotlib import rc_context

    output_dir.mkdir(parents=True, exist_ok=True)
    overlap_guard = parameters["method"] == GUARDED_METHOD
    figures = (
        ("01_pinball_by_seed", plot_seed_comparison(scores, rounds, overlap_guard=overlap_guard)),
        ("02_breaches_by_seed", plot_seed_comparison(scores, rounds, breaches=True, overlap_guard=overlap_guard)),
        ("03_volatility_coverage", plot_volatility_coverage(scores, parameters)),
    )
    with rc_context({"pdf.fonttype": 42}):
        for name, figure in figures:
            figure.savefig(output_dir / f"{name}.pdf")
            figure.savefig(output_dir / f"{name}.png", dpi=300)


def save_score_table(scores, rounds, output_file):
    # Report quantile loss and coverage error for the same evaluation dates.
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "model", "group", "scaling", "dates", "pinball_loss", "breaches",
                         "breach_rate", "distance_to_5pct"))
        for seed, models in rounds.items():
            for model in models:
                for group, methods in scores[model].items():
                    for method, (count, loss, breaches) in methods.items():
                        rate = breaches / count
                        writer.writerow((seed, model, group, method, count, loss, breaches, rate, abs(rate - TAIL_LEVEL)))


def save_tradeoff_report(shared, means, lower_tails, fit, rounds, parameters, scores, output_dir):
    # Write test scores using the saved scales, then plot the fit-period search.
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    output_dir.mkdir(parents=True, exist_ok=True)
    selected = parameters["rolling_validation"]["global_weight"]
    support = parameters.get("overlap_support")
    effective = selected * support["all"]["adjustment_fraction"] if support else selected
    with (output_dir / "shrinkage_tradeoff.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "model", "scaling", "dates", "global_adjustment_weight", "pinball_loss", "breaches"))
        for seed, models in rounds.items():
            for model in models:
                for method, (count, loss, breaches) in scores[model]["all"].items():
                    global_weight = effective if method == "global" and "fit_scale_floors" not in parameters else ""
                    writer.writerow((seed, model, method, count, global_weight, loss, breaches))

    rolling = rolling_forecasts(shared, means, lower_tails, fit)
    if not rolling.dates.size:
        print("No completed rolling validation windows to plot.")
        return

    ids = model_ids(rounds)
    positions = {model: index for index, model in enumerate(ids)}
    original = lower_tails[:, rolling.dates]
    adjustment = rolling.global_quantiles - original
    actual = shared["realized_returns_30d"][rolling.dates]
    strengths = np.linspace(0.0, 1.0, 401)
    losses = forecast_losses(original, adjustment, actual, strengths)
    baseline = losses[:, :1]
    if np.any(baseline <= 0.0):
        raise ValueError("Relative score improvement needs a positive original loss for each forecast.")
    gains = 1.0 - losses / baseline

    methods = tuple(model[0] for model in next(iter(rounds.values())))
    colors = ("#2A6884", "#218272", "#976014", "#9F4E7B")[:len(methods)]
    figure = Figure(figsize=(10, 4.3))
    axes = figure.subplots(1, len(rounds), sharey=True)
    figure.subplots_adjust(left=0.10, right=0.98, bottom=0.19, top=0.68, wspace=0.25)
    for ax, (seed, models) in zip(axes, rounds.items(), strict=True):
        selected_models = [positions[model] for model in models]
        for method, values, color in zip(methods, gains[selected_models], colors, strict=True):
            ax.plot(strengths, values, color=color, label=method, linewidth=2)
        ax.axhline(0, color="#696F74", linewidth=0.8)
        ax.axvline(effective, color="#243746", linestyle="--", linewidth=1)
        ax.set_title(f"Seed {seed}", loc="left", fontsize=10, fontweight="bold")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DDE5EB", linewidth=0.75)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Relative pinball score improvement", fontsize=9)
    figure.supxlabel("Share of the proposed adjustment applied", y=0.065, fontsize=10)
    figure.text(0.10, 0.93, "Tail adjustment on rolling fit dates", weight="bold", fontsize=16)
    detail = f"{len(actual)} dates used to compare weights. The dashed line shows the saved weight of {effective:.2%}."
    if "fit_scale_floors" in parameters:
        detail = f"{len(actual)} dates used to compare weights. The dashed line shows the {effective:.2%} weight before the floor."
    figure.text(0.10, 0.86, detail, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.09, 0.83), frameon=False, ncol=4)
    figure.savefig(output_dir / "shrinkage_tradeoff.pdf")
    print(f"Fit-period adjustment fixed at {effective:.2%} for evaluation.")


def main():
    # Read the saved parameters and print both comparisons.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Siyu's final delivery root or an earlier forecast folder.")
    parser.add_argument("parameters_file", type=Path, help="JSON file saved by the fitting script.")
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument("--plot", type=Path, help="Save a three-panel comparison chart to this path.")
    plots.add_argument("--plot-dir", type=Path, help="Save all report figures as PDF and PNG in this folder.")
    plots.add_argument("--abcs-report-dir", type=Path, help="Save combined ABCS figures from the frozen parameters.")
    parser.add_argument("--tradeoff-dir", type=Path, help="Save the A, B, C, and S adjustment tradeoff as a PDF and CSV.")
    parser.add_argument("--scores-csv", type=Path, help="Save loss, breach rates, and distance from 5% by round and group.")
    parser.add_argument("--s-component-parameters", type=Path, metavar="ABC_PARAMETERS",
                        help="Compare S alone using this saved ABC fit and the S scales in the main parameter file.")
    parser.add_argument("--abc-data-dir", type=Path, help="ABC forecast folder for the combined ABCS figures.")
    args = parser.parse_args()
    try:
        parameters = json.loads(args.parameters_file.read_text(encoding="utf-8"))
        if args.abcs_report_dir is not None:
            if args.abc_data_dir is None or args.s_component_parameters is None:
                raise ValueError("The ABCS figures need --abc-data-dir and --s-component-parameters.")
            abc_parameters = json.loads(args.s_component_parameters.read_text(encoding="utf-8"))
            save_abcs_report(args.abc_data_dir, abc_parameters, args.data_dir, parameters, args.abcs_report_dir)
            print(f"\nABCS report figures: {args.abcs_report_dir}")
            return
        if args.s_component_parameters is None:
            scores, paths, rounds = evaluate(args.data_dir, parameters, tradeoff_dir=args.tradeoff_dir)
        else:
            if args.plot is not None or args.plot_dir is not None or args.tradeoff_dir is not None:
                raise ValueError("Use --scores-csv for the S component comparison.")
            abc_parameters = json.loads(args.s_component_parameters.read_text(encoding="utf-8"))
            scores, paths, rounds = evaluate_s_components(args.data_dir, parameters, abc_parameters)
        if args.plot is not None:
            args.plot.parent.mkdir(parents=True, exist_ok=True)
            plot_seed_comparison(scores, rounds, overlap_guard=parameters["method"] == GUARDED_METHOD).savefig(args.plot, dpi=200)
        if args.plot_dir is not None:
            save_report_figures(scores, rounds, parameters, args.plot_dir)
        if args.scores_csv is not None:
            save_score_table(scores, rounds, args.scores_csv)
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print_model_comparison(scores, paths, rounds)
    if args.s_component_parameters is None:
        print_model_ranking(scores, rounds)
    if args.plot is not None:
        print(f"\nComparison chart: {args.plot}")
    if args.plot_dir is not None:
        print(f"\nReport figures: {args.plot_dir}")
    if args.tradeoff_dir is not None:
        print(f"\nAdjustment tradeoff: {args.tradeoff_dir}")


if __name__ == "__main__":
    main()
