# Data Dictionary — CSCD92 Final Market Generators (schema `final-six-generators-v1`)

## General conventions

- **Origins.** 159 forecast origins: development-validation indices 49–207, 2016-03-11 → 2016-10-25. The information cutoff equals the origin date. Each target is the next 30 trading days.
- **Units.** Returns are decimal log returns. Volatility is a daily decimal standard deviation, not annualized. Prices are in index points relative to a chosen P0. Dates are ISO `YYYY-MM-DD`.
- **NPZ files.** All NPZ files load with `np.load(path, allow_pickle=False)`. String arrays are fixed-width Unicode. `metadata` is a JSON string.

## `02_Tail_Calibration_Data/<instance>.npz`

| Field | Shape / type | Meaning |
|---|---|---|
| `simulated_returns_30d` | [159, 10000] float64 | Simulated 30-day cumulative log returns, all 10,000 paths, frozen order |
| `realized_returns_30d` | [159] float64 | Observed 30-day cumulative log return (**ex post**) |
| `historical_volatility_20d` | [159] float64 | ddof = 0 std of the last 20 observed daily log returns through the origin (**origin-known**) |
| `origin_dates`, `information_cutoff_dates`, `target_start_dates`, `target_end_dates` | [159] str | Dates |
| `origin_index` | [159] int | Index in the 237-day development-validation segment (0 = 2015-12-30) |
| `model_id`, `mechanism` | str | For example `S4_30_101` and `S4_30` |
| `matched_seed` | int | 101/202/303; −1 for A (shared) |
| `mixture_weights` (mixtures only) | [159, 3] float64 | Frozen weights ordered (A, B_s, C_s) |
| `allocated_path_counts` (mixtures only) | [159, 3] int | Paths taken from each candidate (largest-remainder allocation of 10,000) |
| `record_type` (mixtures only) | [159] str | `mixed` or `exact_one_hot` (pure reference) |
| `candidate_ids` (mixtures only) | [3] str | `A`, `B<s>`, `C<s>` |
| `metadata` | JSON | Schema, units, terminal convention, sample note |

## `03_Full_Daily_Paths/<store path>/origin_XXX.npz`

These are the original frozen archives, byte-identical. Each has two fields:
- `paths`:
  - A: prices [10000, 31] with P0 = 100;
  - B/C: daily log returns [10000, 30].
- `metadata`: a JSON string with model identity, dates, `conditional_mean`/`conditional_std` (day 1 only), `nu`, the RNG description and `realized` (ex post).

The index `07_Manifests/base_archive_index.csv` maps (candidate, origin date) to the relative path and SHA-256.

## `05_Path_Mappings/<mixture instance>.npz`

| Field | Shape | Meaning |
|---|---|---|
| `row_maps` | [159, 10000, 2] uint16 | (candidate ordinal into `candidate_ids`, source row in that base archive) for each delivered path, in frozen order |
| `candidate_ids` | [3] | A, B_s, C_s |
| `record_type`, `allocated_path_counts`, `origin_dates` | [159], [159, 3], [159] | As above |
| `row_map_sha256`, `daily_sha256`, `terminal_sha256` | [159] str | SHA-256 of the row map (`<u2`) and of the rebuilt daily and terminal arrays (`<f8`), matching the frozen research records |

## `04_Mixture_Weights/`

**`mixture_weights.csv`.** One row per (instance, origin) with:
- the weights (full-precision `repr`), allocated counts and record type;
- the history window: `history_first_origin`, `history_last_origin`, `history_last_completion`. This is the 20 completed forecasts, i = t − h − 19 … t − h, with h = 5 for S3 and S4-5 and h = 30 for S4-30;
- `weight_sha256` and the candidate ids.

**`mixture_weights.npz`.** Exact float64 weights per instance, [159, 3].

## `06_Market_Information/`

**`origin_known.npz` / `.csv`** (available at the origin close):
- `origin_dates`, `information_cutoff_dates`, `origin_index`;
- `origin_adjusted_close`;
- `prior_20_returns` [159, 20] and `prior_20_dates` [159, 20];
- `historical_volatility_20d`;
- `target_start_dates`, `target_end_dates`.

**`realized_outcomes.npz` / `.csv`** (ex post; not a forecast input):
- `realized_daily_returns` [159, 30] and `realized_daily_dates` [159, 30];
- `realized_returns_30d` [159];
- `realized_target_sha256` [159], the SHA-256 of the `<f8` realized daily vector.

## Not included

- Pathwise conditional volatility (never saved).
- Equal mixture, original S, PathHard, fixed controls and Oracle methods. These are research artifacts that remain archived.
- Fan's hedging packages or checkpoints.
- Any data after 2016-12-07.
