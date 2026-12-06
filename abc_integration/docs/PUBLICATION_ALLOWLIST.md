# Proposed GitHub publication allowlist (NOT approved)

Nothing may be pushed until the owner confirms all of the following:
- repository privacy;
- collaborator permissions;
- data and model redistribution rights;
- the final file list.

Last verified state (2026-12-05, read-only API): the team repository is **public**. The active GitHub account has `pull` permission only (no `push`, `admin` or `maintain`). Branch tips: `main` = `siyu` = `faca2a7`; `leyan` = `6b0a9f4`. No remote branch, pull request or setting has been changed.

## A. Private repository candidates (code and documentation; after owner approval and privacy change)

| Path in `abc_integration/` | Notes |
|---|---|
| `__init__.py`, `forecast_loader.py`, `manifests.py`, `calibration_export.py`, `export_forecast.py` | Reader and export. They contain no data and no absolute paths. |
| `portable_neural.py` | Inference arithmetic only; weights are not included. |
| `frozen_models.py` | Requires the research source; label it as such. |
| `vol_reconstruction.py` | Must be labelled PROPOSED; not approved for use on the frozen collection. |
| `tools/*.py` | Research-side guarded tools. They need the research project to run and contain no paths. |
| `tests/*.py` | Synthetic only. |
| `baseline_stats.py`, `package_docs/*` | Statistics code, package documentation templates and the standalone example. They contain no data. |
| `README.md`, `DATA_DICTIONARY.md`, `requirements-reader.txt`, `.gitignore`, `docs/*.md` | Re-run the sanitization scan before pushing. |
| `PREPUBLICATION_REPORT.md` (Codex) | It names a GitHub login and the teammate's repository commit. Confirm that disclosure first. |

## B. Private repository or private storage, only with redistribution approval

| Item | Why approval is needed |
|---|---|
| `manifests/abc_forecast_manifest.csv`, `manifests/s_forecast_references.csv` | Dates, relative paths, hashes and selected generator identities. They contain no realized returns, but are derived from index data. |
| `selector/source/*.py`, `selector/selector_config.json`, `selector/frozen/*.json` | Research code and frozen selector metadata. The freeze manifest contains research-relative paths. |
| `models/*` (A fit, six `.weights.h5`, six `weights.npz`, `training.json`, `batch_audit.json`, synthetic parity fixtures) | Models are trained on index data and the normalizers are derived from it. |
| `manifests/phase2_frozen_manifest.json`, `reports/*.md` | Need a sanitization review (relative research paths, incident details). |

## C. Access-controlled private storage only (contains realized development-validation returns or index data)

- `restricted/origin_metadata.csv`: realized targets, origin adjusted closes and trailing volatility.
- `restricted/abc_scores/*.csv`: per-origin scores with realized returns.
- `restricted/selector_results/*`: selection traces, paired comparisons and score histories.
- Exported calibration arrays (`write_inputs` output).
- The original 4,746 simulation path NPZ files (`realized` is embedded in their metadata).

## C2. Calibration delivery package `ABCS_Tail_Calibration_20261205/` (private delivery only; never Git)

All folders contain realized development-validation returns, index closes or values derived from them.

**Proposed first delivery to Leyan** (after redistribution approval):
- `01_common_origins_188/` (10 files);
- `README.md`, `DATA_DICTIONARY.md`, `example_load.py`, `manifest.json`.

**Optional additions:**
- `02_full_abc_origins_208/`;
- `03_baseline_metrics/`, `04_market_information/`, `05_selector_information/`;
- `06_path_references/`, which holds the daily-path manifest, the S references and the OneDrive notes.

**Daily path store.** The 4,746 NPZ files (3.80 GiB) go to private OneDrive sharing only. Stage them with `tools/stage_daily_paths.py`. Do not create public links.

## D. Never publish

- The full 1,187-observation development dataset, its `docs/` copy, and any `sp500*` market data or other holdout-bearing file.
- Guard audit logs and event streams. They contain absolute local paths, and the private audit and staging directories also contain personal paths.
- December 3 near-equal-batch neural checkpoints presented as official models.
- Legacy `sec55_sp500` hedge checkpoints presented as compatible with ABC.
- Credentials, tokens, `.env` files and virtual environments.

## Required checks immediately before any push (after approval)

1. Re-check repository privacy, permissions and branch tips.
2. Rebase onto the current `main`. Do not overwrite `leyan` or `siyu`. Never force-push.
3. Run `git status` and `git diff --stat` against the approved list. Confirm that no `*.npz`, `*.h5`, `*.csv`, `*.jsonl` or audit file is staged.
4. Run a secret and absolute-path scan of the staged files.
5. Run the synthetic test suite.
