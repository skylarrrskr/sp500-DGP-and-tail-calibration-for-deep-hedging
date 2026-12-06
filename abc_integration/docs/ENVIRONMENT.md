# Dependencies and environments

Keep these environments separate. Nothing here upgrades or downgrades the official research environment.

## 1. Standalone forecast reader and tail-calibration export (verified)

**Modules.** `forecast_loader.py`, `manifests.py`, `calibration_export.py`, `export_forecast.py`.

**Dependencies.** NumPy plus the Python standard library. The modules do not need TensorFlow, SciPy or the research source tree.

**Verified environments.**

| Environment | What was verified | Result |
|---|---|---|
| Python 3.11 / NumPy 1.26.4 (research virtual environment) | Synthetic tests | Passed |
| Python 3.11 / NumPy 1.26.4 | Guarded formal export verification on the frozen artifacts | Passed |
| Python 3.12.8 / NumPy 2.3.5, no research source on the import path | Synthetic tests | Passed |
| Python 3.12.8 / NumPy 2.3.5 | Guarded cross-environment check that rebuilt selected exports from the frozen artifacts | Bitwise-identical SHA-256 array digests; see the integration report |

**Not verified.** Python 3.13 (shown in the teammate README) was not available locally and was not tested.

**Data access.** The reader needs two things:
- an artifact store laid out like the research `dgp_extension/results/v2`;
- the private bundle (manifests and restricted origin metadata).

The research directory is not required. Any process that opens the research tree itself must run under the canonical isolation guard.

## 2. NumPy-only B/C one-step inference (verified on synthetic inputs)

**Modules.** `portable_neural.py` with `weights.npz` and `training.json` per model.

**Verification so far.**
- In the research environment, the weights exported from the official Keras checkpoints are bitwise identical to the checkpoint arrays.
- Predictions match the original `NeuralGenerator` bitwise on 512 synthetic histories per model.
- Under Python 3.12.8 / NumPy 2.3.5, re-evaluating the same synthetic reference histories gave bitwise-identical results for all six models.

**Limits.**
- This is a one-step predictor only. It does not simulate and is not a full portable path generator.
- Parity is verified on synthetic inputs only. For any new platform, re-run `check_reference` before trusting results.

## 3. Research environment (unchanged)

Python 3.11 with TensorFlow 2.20.0, Keras 3.10.0, NumPy 1.26.4 and SciPy 1.17.0. It is required for:
- the original `.weights.h5` checkpoints;
- `frozen_models.load_neural`;
- the research-side tools in `tools/`;
- synthetic volatility feasibility tests.

## 4. Teammate environment (`leyan` branch)

NumPy 2.3.5 and TensorFlow 2.21.0; the README illustrates Python 3.13.

- **Reader:** compatible with NumPy 2.3.5 (see section 1).
- **Original checkpoints:** loading the `.weights.h5` checkpoints with TensorFlow 2.21.0 has **not** been verified. Use the NumPy weight export instead.
- **Dependency sets:** do not merge `requirements.txt` sets between environments without a separate test.

## Requirements files

- `requirements-reader.txt`: reader only.
- No requirements file is provided for neural inference beyond NumPy. The research environment is documented in the research project's own `requirements.txt`.
