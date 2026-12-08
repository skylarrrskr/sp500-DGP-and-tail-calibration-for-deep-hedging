# Frozen ABCS integration — local staging only (NOT approved for publication)

This package lets the tail-calibration and deep-hedging workflows read the frozen S&P 500 development-validation forecasts of four methods. It never fits, trains, simulates or modifies anything.

| Method | Frozen identity |
|---|---|
| **A** | GJR-GARCH with Student-t shocks, fitted on 712 training returns. |
| **B** | Neural volatility model; learning rate 0.0005; seeds 101/202/303. |
| **C** | Neural mean and volatility model; learning rate 0.001; seeds 101/202/303. |
| **S** | Original frozen selector. S101/S202/S303 pick A, B{seed} or C{seed} at each origin from the trailing 20 one-day CRPS. |

B and C were trained with strict batch size 128.

**Evidence status.** All results are development-validation evidence; validation data also informed model selection. S did **not** consistently outperform C: C beat S at the 5- and 30-day horizons in every seed. The research reports are listed in `docs/ABCS_INTEGRATION_REPORT.md`.

Do not upload model weights, data, simulation paths, scores or metadata. See `docs/PUBLICATION_ALLOWLIST.md`.

## Layout

| Path | Role | Dependencies |
|---|---|---|
| `forecast_loader.py` | Verified single-artifact reader (Codex), extended with provenance fields | NumPy |
| `manifests.py` | Reference-manifest readers, path-containment checks, frozen seed mapping | Standard library |
| `calibration_export.py` | Leyan-compatible `[origin, path]`, `[origin]`, `[origin]` arrays for A/B/C/S; common-origin option; explicit P0 and path subsets; no-overwrite writer | NumPy |
| `portable_neural.py` | One-step B/C inference from `weights.npz` | NumPy |
| `baseline_stats.py` | Pre-calibration predictive statistics, including quantiles (`method='linear'`), and the ex-post ECDF | NumPy |
| `package_docs/` | README, data dictionary, OneDrive notes and standalone `example_load.py` copied into the delivery package | NumPy |
| `export_forecast.py`, `frozen_models.py` | Codex single-forecast export and research-environment model loader | — |
| `vol_reconstruction.py` | **Proposed** conditional-volatility reconstruction; synthetic use only | NumPy |
| `tools/` | Research-side guarded builders and verifiers | Run from the research root under the isolation guard |
| `tests/` | Synthetic tests only | — |
| `docs/` | Integration report, environment notes, allowlist, volatility feasibility and protocol, Fan compatibility requirements | — |

## Data the reader needs (supplied privately, never committed)

1. **Artifact store.** A directory laid out like the research `dgp_extension/results/v2`. Paths are resolved relative to it, and each file is checked against its SHA-256 before use.
2. **Private bundle.** Contains:
   - `manifests/abc_forecast_manifest.csv` (4,746 artifacts);
   - `manifests/s_forecast_references.csv` (1,854 S references);
   - `restricted/origin_metadata.csv` (cutoffs, trailing volatility, realized targets, origin closes);
   - models, selector source and configuration, traces and reports;
   - `bundle_manifest.json` with SHA-256 hashes.

## Tail-calibration usage (after approval)

```python
from abc_integration import calibration_export as ce
x = ce.abc_inputs(store, bundle, 'C101', horizon=30)                        # 208 origins x 10,000 paths
s = ce.s_inputs(store, bundle, 101, horizon=30)                             # 188 origins, selected artifacts
c = ce.abc_inputs(store, bundle, 'A', horizon=30, origins='selector_common')  # same 188 origins as S
simulated, realized, volatility = s.leyan_arrays()   # inputs for calibration.fit_calibration
```

- **Path counts.** All 10,000 paths are kept. The teammate's example uses 1,000 paths. A subset requires `path_limit=k, allow_path_subset=True`, takes the first k saved paths (no random resampling) and is recorded in the output.
- **Volatility definition.** `trailing_vol_20d` is the `ddof=0` standard deviation of the 20 observed returns through the origin date. Confirm that it matches the risk-classification definition before use.
- **Daily paths.** `include_daily=True` adds daily returns.
- **Prices.** `daily_prices(x, initial_prices(bundle, x.origin_index, convention))` requires an explicit convention: `normalized_100` or `actual_origin_adjusted_close`.
- **Writing.** `write_inputs` refuses to overwrite an existing file.

## Running tests and tools

**Synthetic tests (portable).** These need only NumPy and pytest:

```
python -m pytest abc_integration/tests -q -p no:cacheprovider
```

Tests that need the research source are skipped automatically.

**From the research root.** Run tests and tools under the canonical guard, with this checkout on `PYTHONPATH` and a new audit log path outside the checkout:

```
python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- pytest <checkout>/abc_integration/tests -q -p no:cacheprovider
python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- abc_integration.tools.build_private_bundle --out <new dir>
python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- abc_integration.tools.verify_exports --bundle <bundle> --summary <new json>
python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- abc_integration.tools.build_calibration_package --bundle <bundle> --out <new dir>
python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- abc_integration.tools.verify_calibration_package --package <dir> --summary <new json>
python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- abc_integration.tools.stage_daily_paths --manifest <dir>/06_path_references/daily_path_manifest.csv --dest <new dir> --dry-run --summary <new json>
```

The resulting delivery package is self-contained. Recipients use only NumPy and its `example_load.py`; see `package_docs/README.md`.

## Codex model loader (research environment only)

- `frozen_models.load_garch(staging)` and `next_garch_distribution(...)` give A's next-day distribution.
- `frozen_models.load_neural(staging, 'B', 101)` returns the research `NeuralGenerator`. It requires the research source and TensorFlow 2.20.0, and must run under the guard.
- The NumPy-only alternative is `portable_neural.load_portable_neural(bundle/'models'/'B101', expected_weights_sha256=...)`. It is verified bitwise on synthetic inputs and is a one-step predictor, not a path simulator.

## Limits

- Conditional volatility trajectories were not saved. Do not substitute trailing volatility for them.
- Compatibility with Fan's hedging workflow is unresolved; see `docs/FAN_COMPATIBILITY_REQUIREMENTS.md`.
- Never match by integer origin ID. Always match by origin date and cutoff.

## Final six-mechanism delivery (2026-12-08)

`final_generators.FinalDelivery(root)` reads the final team delivery. It covers 16 generator instances (A; B, C, S3-Dynamic, S4-5-Dynamic and S4-30-Dynamic, each with matched groups 101/202/303) at 159 thirty-day origins, with 10,000 complete paths each.

It returns:
- Leyan's calibration arrays;
- origin-known market information and ex-post outcomes, kept separate;
- complete daily paths `[10000, 30]` rebuilt from frozen ordered row maps;
- prices `[10000, 31]` for an explicit P0;
- per-row provenance.

`reproduce/` documents and reproduces the frozen S3 and S4 weight algorithms. Ordinary loading does not need it.

See `docs/FINAL_SIX_GENERATOR_DELIVERY.md` and `package_docs/final_delivery/`. The data are supplied separately and are never committed.
