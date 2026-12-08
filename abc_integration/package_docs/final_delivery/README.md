# CSCD92 Final Market Generators (2026-12-08)

This package contains the frozen S&P 500 market generators for team use: six mechanisms in 16 generator instances, at 159 common thirty-day forecast origins, with 10,000 complete paths each.

**Restricted team data.** It is derived from the development-validation period only (forecast origins 2016-03-11 → 2016-10-25; targets end by 2016-12-07). It is **not** an independent test set: the same period informed model and checkpoint selection. Do not redistribute it outside the named team.

| Mechanism | Instances | Definition |
|---|---|---|
| A | `A` (shared by all seed groups) | GJR-GARCH with Student-t shocks, fitted on 712 training returns (2013-03-06 → 2015-12-30) |
| B | `B101`, `B202`, `B303` | Neural conditional-volatility generator, learning rate 0.0005, strict batch 128 |
| C | `C101`, `C202`, `C303` | Neural conditional-mean and -volatility generator, learning rate 0.001, strict batch 128 |
| S3-Dynamic | `S3_101`, `S3_202`, `S3_303` | Mixture of (A, B_s, C_s) weighted by inverse mean five-day Energy Score over the 20 latest completed forecasts |
| S4-5-Dynamic | `S4_5_101`, … | Mixture weights minimizing the 20-forecast historical five-day daily-vector Energy Score on the simplex |
| S4-30-Dynamic | `S4_30_101`, … | Same as S4-5, with the thirty-day cumulative-grid Energy Score (days 5, 10, …, 30) |

- **Matched groups.** B, C and the mixtures use matched groups 101/202/303. Group s always combines A, B_s and C_s. The groups share one realized market history and are not independent observations.
- **Mixture paths.** Each mixture holds exactly 10,000 complete paths. They are taken row by row from the original base paths in a frozen order, so a path is never spliced across models.
- **Pure-model records.** Some S4 records give a single model weight 1. These records reference that model's paths directly, with an identity row map.

## Layout

| Folder | Contents |
|---|---|
| `01_Frozen_Model_Weights/` | A fit (`garch_fit.json`). For B/C: Keras checkpoint `weights.weights.h5`, `training.json` (normalizers, ν, fixed mean), `batch_audit.json`, a NumPy export `weights.npz` and its synthetic parity reference. |
| `02_Tail_Calibration_Data/` | One NPZ per instance (16) with Leyan's arrays (see the data dictionary) |
| `03_Full_Daily_Paths/` | 1,113 original base archives (7 base instances × 159 origins), byte-identical copies |
| `04_Mixture_Weights/` | Frozen weights, allocated path counts and causal history windows (CSV and exact float64 NPZ) |
| `05_Path_Mappings/` | Ordered row maps `[159, 10000, 2]` = (candidate ordinal, source row) per mixture instance, with frozen SHA-256 values |
| `06_Market_Information/` | `origin_known.*` (available at the origin) and `realized_outcomes.*` (ex post), kept in separate files |
| `07_Manifests/` | `delivery_manifest.csv` (SHA-256 of every file), `instances.csv`, `base_archive_index.csv`, provenance |

## Quick start (NumPy only)

```bash
python example_leyan.py      # calibration arrays for one instance and origin
python example_fan.py        # complete daily paths and prices for one instance and origin
```

With the team repository (`abc_integration`), full SHA-256 checking is available:

```python
from abc_integration.final_generators import FinalDelivery
d = FinalDelivery('<path to this folder>')
x = d.calibration('S3_202')['simulated_returns_30d']          # [159, 10000]
daily = d.daily_returns('S4_30_101', '2016-04-25')            # [10000, 30]
prices = d.prices('S4_30_101', '2016-04-25', initial_price=100.0)   # [10000, 31]
```

## Conventions

- **Returns.** Decimal log returns throughout. Nothing is clipped, winsorized or dropped.
- **Thirty-day terminal returns.**
  - A: log(P30/P0) of the saved prices.
  - B/C: the sum of saved daily returns.
  - Mixtures: the terminal of each selected source row.
- **Daily returns.**
  - A: log ratios of the saved prices. These carry exp/log roundoff relative to the generator's internal innovations.
  - B/C: the saved arrays.
- **Prices.** A uses the saved P0 = 100 archive rescaled to the chosen P0. B/C use P_k = P0·exp(Σ r_j).
- **`historical_volatility_20d`.** The population standard deviation (ddof = 0) of the 20 observed daily log returns ending on the origin date, inclusive. It is not annualized and is known at the origin.
- **Pathwise conditional volatility is not available.** The generators did not save it. Trailing historical volatility is a different quantity and must not be used as a substitute.
- **Joining records.** Join by origin date and cutoff, never by row position or by external window IDs.

## Integrity

`07_Manifests/delivery_manifest.csv` lists the SHA-256 and size of every file. The `FinalDelivery` reader checks each file on first use and refuses corrupted, modified or missing files.
