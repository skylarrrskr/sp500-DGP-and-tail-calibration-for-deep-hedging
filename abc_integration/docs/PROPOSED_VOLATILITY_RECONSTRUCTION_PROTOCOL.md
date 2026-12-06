# PROPOSED conditional-volatility reconstruction and verification protocol

Status: **proposal only; not approved; not executed.** This protocol does not change Master Research Protocol V2, any frozen model, Model S or any saved path. Execution needs explicit owner approval of every item in section 1.

## 1. Decisions required from the owner

1. **Approval to run inference over saved paths.** This means running frozen-model inference (B/C) and the GJR-GARCH recursion (A) over saved development-validation paths. No new market paths are generated.
2. **Seeded random-number identity check.** Approve or reject re-drawing the original Student-t shocks from the recorded `SeedSequence([20261129, h, origin_index])`. This is verification only; the draws are never saved as paths.
3. **Scope.** Choose the horizons (proposed: 30-day only, which is what hedging uses) and the models (proposed: A plus the six official B/C seeds). Model S needs no separate reconstruction, because it resolves to the selected candidate's reconstruction per origin.
4. **Day-0 convention for B/C.** Choose one:
   - (a) keep the existing neural-wrapper convention, where day 0 equals the σ of return 1;
   - (b) define an origin-day σ, `predict(history through origin-1)`, analogous to A's filtered origin-day σ;
   - (c) provide both, clearly labelled.
   
   For A, keep the original convention.
5. **Storage.** Choose between on-demand computation (recommended; nothing duplicated) and saving arrays in private storage. Saving would add about 3.3 GB for 30-day float64 arrays; the alternative is a reduced representation, such as only the decision days 0, 5, …, 25 used by the legacy interface.

## 2. Inputs (all development-only)

- The official frozen manifests and model hashes: one A and six B/C (strict batch size 128).
- The staged 949-row development file: returns through each origin only. No holdout-bearing source is opened.
- Saved artifacts, each verified by SHA-256 before use.

## 3. Procedure (per model, horizon and origin)

1. Verify the artifact hash, metadata, dates, model identity and path count (10,000).
2. Build the origin state:
   - A: `Garch.state_after(validation returns[:i])` using the frozen fit. Recompute it, and check that `sqrt(var1)/100` equals the metadata `conditional_std`.
   - B/C: take the 20 observed returns through the origin date.
3. Reconstruct:
   - A: `garch_sigma_from_prices`.
   - B/C: `neural_sigma_from_returns`, using the original `NeuralGenerator.predict` (or the bitwise-verified NumPy port) with the original batch shape `[10000, 22]`, single-threaded BLAS and the research environment.
4. **Check 1.** Day-1 σ equals the metadata `conditional_std` for every path. This must be exact for B/C; for A, record the difference. For C, also compare the day-1 mean with `conditional_mean`.
5. **Check 2** (only if approved). Re-draw the standardized shocks sequentially and compare them with the reconstructed residuals. Acceptance tolerances are fixed before execution:
   - B/C: maximum absolute gap ≤ 1e-12;
   - A: ≤ 1e-9, which covers exp/log roundoff (synthetic maximum observed: 4.5e-13).
6. **Check 3.** All σ values are finite and positive. Report σ ranges; do not clip.
7. Record the per-artifact maximum gaps, the environment (Python, NumPy, BLAS threads) and the code hashes.

## 4. Stop conditions

Stop and report without modifying anything if any of the following occurs:
- a hash or metadata mismatch;
- a failure of check 1;
- any check-2 gap above tolerance;
- a non-finite σ;
- any blocked guard event.

Never relax tolerances after seeing results.

## 5. Outputs

All outputs go to new private paths, written with no-overwrite mode:
- a verification summary;
- an optional reconstructed-array store with a SHA-256 manifest;
- a guard audit log.

Every array is labelled with its timing convention (A or neural-wrapper), its provenance ("reconstructed from saved paths; consistent with the original random-number identity to tolerance X") and the statement "no saved original volatility exists for comparison".

## 6. Not covered

This protocol does not cover:
- new simulations;
- hedging inputs, premiums or contract dates (see the Fan compatibility requirements);
- the risk-grouping trailing volatility, which is already defined;
- Phase 3B or Phase 4 work;
- any holdout access.
