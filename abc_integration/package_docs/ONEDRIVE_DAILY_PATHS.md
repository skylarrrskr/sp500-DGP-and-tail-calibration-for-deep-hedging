# Complete daily simulation paths — private sharing notes

Nothing has been uploaded or shared, and no link has been created. Sharing requires owner approval of redistribution and of the recipients.

## What to share

- The 4,746 original forecast artifacts listed in `daily_path_manifest.csv`, 4,080,055,035 bytes in total (3.80 GiB). That is 678 artifacts for each of A, B101–B303 and C101–C303, at the 1-, 5- and 30-day horizons.
- Model S needs no extra files: `s_forecast_references.csv` points to those same artifacts.

## Required layout

Recipients must recreate this tree under any root folder (the "store root"):

```
<store root>/recovery_formal_20261203/A/h{1,5,30}/origin_NNN.npz
<store root>/phase2_b128_20261205/B_lr0.0005_seed{101,202,303}/h{1,5,30}/origin_NNN.npz
<store root>/phase2_b128_20261205/C_lr0.001_seed{101,202,303}/h{1,5,30}/origin_NNN.npz
```

Do **not** share the parent research folders as they are. They also contain:
- historical non-official candidates (B at learning rate 0.001, C at learning rate 0.0005);
- training checkpoints;
- older runs.

## Loading and checking a daily artifact

1. Verify the file's SHA-256 against the manifest.
2. Load it with `numpy.load(path, allow_pickle=False)`.
3. Read `paths` and `metadata`:
   - A: prices `[10000, h+1]` starting at 100.
   - B/C: daily log returns `[10000, h]`.

See `load_daily_artifact` in `example_load.py`.

## Staging

The owner chooses the destination; the copy has not been made. A staging copy needs about 3.80 GiB of extra disk space. Copy only the listed files, verify every hash after copying, and never overwrite. The integration code provides `abc_integration.tools.stage_daily_paths`, which:
- checks every source hash;
- checks free space at the destination;
- copies in exclusive-create mode;
- re-verifies each copy.

Running it with `--dry-run` copies nothing.
