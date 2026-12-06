# CSCD92 ABCS team handoff — OneDrive staging proposal (2026-12-06; NOT executed)

The owner accepted the final calibration package. This report prepares the private OneDrive sharing folder.
- Nothing has been copied into OneDrive.
- No synchronization was started.
- No sharing link or permission was created.

## 1. Destination and synchronization status

| Item | Value |
|---|---|
| OneDrive account | Business account `Business1` (University of Toronto). No personal OneDrive is configured. |
| Synchronized root | The `OneDrive - University of Toronto` folder in the owner's user profile; the exact absolute path is reported to the owner only. |
| Proposed destination | `<OneDrive root>/CSCD92_ABCS_Team_Handoff/`. It does not exist yet. |
| Client status at check time | The main `OneDrive.exe` sync client was **not running**; only the `OneDrive.Sync.Service.exe` helper was running. Synchronization therefore appeared inactive. Files placed in the folder will upload when the client runs. |
| Existing research files | Fully local; no online-only placeholders. They already sit inside the synchronized folder, so the owner's own account already holds them. That is not sharing. |
| Disk | 78.6 GB free; the copy needs 4.34 GB. Upload quota was not checked. |

## 2. Proposed contents (from the plan-mode `SHARING_MANIFEST.json`)

```
CSCD92_ABCS_Team_Handoff/
  TEAM_HANDOFF_README.md
  SHARING_MANIFEST.json                 4,777 entries with size and SHA-256 (paths are relative)
  01_Tail_Calibration_Data/             final package, 30 files, 259.4 MB (incl. manifest.json)
  02_Full_Daily_Paths/                  4,746 official artifacts, 4,080,055,035 bytes
    recovery_formal_20261203/A/h{1,5,30}/origin_NNN.npz
    phase2_b128_20261205/{B_lr0.0005,C_lr0.001}_seed{101,202,303}/h{1,5,30}/origin_NNN.npz
```

- **Total:** 4,339,495,068 bytes of data plus about 1.2 MB for `SHARING_MANIFEST.json`, which is 4,340,651,584 bytes (about 4.04 GiB).
- **Model S:** S adds no files. Its 1,854 references resolve to 1,474 of these artifacts.
- **Package build:** only the final package build is included. The superseded first build is excluded.

## 3. Sharing verification (guarded `plan` mode; audit `completed`, 0 blocked)

**Hashes**
- All 30 calibration-package files were hash-verified against the package `manifest.json`.
- All 4,746 daily artifacts were hash- and size-verified against the path manifest.

**Daily artifacts**
- Each lies in one of the seven official directories, under `h1`, `h5` or `h30`.
- Each carries the identity hash of an official model.
- Origins and targets fall between 2015-12-30 and 2016-12-07; there is no retrospective holdout date.

**Excluded content**

No planned path matches any of the following:
- superseded builds;
- audit logs or event files;
- `.h5` checkpoints or `train/` folders;
- `sp500*` data;
- non-official candidates (`B_lr0.001`, `C_lr0.0005`);
- historical December 3 runs;
- smoke runs;
- private bundles;
- Codex material;
- credentials.

**Content scans**
- Text files (`.md`, `.py`, `.json`, `.csv`) contain no absolute local paths and no secret-like strings.
- Data files contain no date after 2016-12-07.
- The full original 1,187-row dataset is not included.

**Loader**
- All 1,854 S references and all 564 S rows resolve inside `02_Full_Daily_Paths/`.
- Under Python 3.12.8 / NumPy 2.3.5, `example_load.py --store 02_Full_Daily_Paths` ran against a miniature copy of the proposed layout. It loaded the referenced original artifact and matched the cumulative returns exactly.

**Frozen research artifacts**
- 4,851 files were unchanged after this step.
- The final package still matches its `manifest.json`.

The first plan attempt stopped on a tool defect before writing anything: NumPy 1.26 cannot take the maximum of a string array. Its failed audit is preserved. The tool was fixed and rerun.

## 4. Staging commands (run only after owner approval of destination and redistribution)

From the research project root in PowerShell, replace `<checkout>`, `<claude-workspace>` and `<OneDrive root>` with the reported local paths:

```powershell
$env:PYTHONPATH = '<checkout>'
$env:PYTHONDONTWRITEBYTECODE = '1'
.venv\Scripts\python.exe -m dgp_extension.v2.isolation_guard `
  --audit-log '<claude-workspace>\audit\team_handoff_execute_access.json' -- `
  abc_integration.tools.stage_team_handoff `
  --package  '<claude-workspace>\ABCS_Tail_Calibration_20261205' `
  --proposal '<claude-workspace>\team_handoff_proposal_20261206' `
  --mode execute `
  --dest '<OneDrive root>\CSCD92_ABCS_Team_Handoff' `
  --summary '<claude-workspace>\audit\team_handoff_execute_summary.json'
```

**What `execute` does**
1. Repeats every plan check.
2. Refuses to proceed if the plan-mode `SHARING_MANIFEST.json` no longer matches.
3. Requires the destination to be new.
4. Copies with exclusive create and re-hashes every copy.
5. Confirms that the folder contains exactly the planned files.

It never shares anything.

**After execution**
1. Start or resume the OneDrive client so the folder uploads.
2. In OneDrive, share the folder with **specific people only**. Do not use "anyone with the link".
3. Leyan can begin with `01_Tail_Calibration_Data/` alone.

## 5. Remaining blockers

1. Owner confirmation of redistribution rights and recipients.
2. Owner approval of the exact destination.
3. GitHub: the repository is public, `Nioki-Ma` has pull-only access, and the commit email is not yet verified on the account. See [GITHUB_SIYU_PUBLICATION_PLAN.md](GITHUB_SIYU_PUBLICATION_PLAN.md).
