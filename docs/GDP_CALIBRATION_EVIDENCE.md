# GDP calibration evidence and compatibility

Read-only audit, 2026-09-16. **The saved GDP calibration PASS does not establish compatibility with the current model or deployment cadence.** A new dated research gate can be rebuilt from the frozen vintage inputs after rerunning the current forecasting policy. Existing forecast/error artifacts alone cannot establish a current production gate.

## What the legacy gate actually validates

- [gdp_calibration_validation.md](../results/backtest/gdp_calibration_validation.md) reports PASS on eight ex-COVID target quarters, 2024-Q2 through 2026-Q1. Reported OOS interval coverage is 87.5% at 90% nominal and 75% at 80% nominal. Probability decision is KEEP: the wired probabilities are the unchanged bootstrap baseline. Passing the wired-Brier comparison therefore does not establish probability improvement.
- [gdp_walkforward_results.csv](../results/backtest/gdp_walkforward_results.csv) contains 45 target-quarter rows (2015-Q1–2026-Q1), 42 excluding COVID. It lacks forecast dates, outcome release dates, model versions, fit receipts and provenance. The [quarterly backtest](../src/gdp/backtest/walk_forward.py) takes `actual` from its supplied quarterly panel; the CSV does not certify first-release outcome vintages.
- [calibration_validation.py](../src/gdp/backtest/calibration_validation.py) selects history by earlier target-quarter `date`, not outcome release before forecast emission. This metadata cannot verify publication-time causality, actual daily forecast horizons or scheduled coefficient refits. The old evaluation should remain historical evidence, not be relabeled as a current gate.

## Production currently accepts unstamped calibration history

[error_store.py](../src/gdp/nowcast/error_store.py) rebuilds from the existing walk-forward CSV. Its `oos_calibrator/1` schema stores anonymous numerical errors and settings, without target dates, release dates, forecast identities, model/config signatures, cadence or source hashes. The local [gdp_oos_error_store.json](../data/processed/gdp_oos_error_store.json) contains 42 pooled errors.

[quarterly_update.py](../src/gdp/quarterly_update.py) rebuilds that store while fitting a new bundle, but does not regenerate the legacy quarterly CSV in that step. A newly fitted model therefore does not imply newly compatible calibration errors. [daily_update.py](../src/gdp/daily_update.py) prefers bundle calibration state, otherwise loads the JSON/CSV fallback, and permits a numerically valid pooled OOS interval to override conditional/bootstrap bounds. This path checks usable bounds, not statistical-policy compatibility. Its comment references `calibration_validation.md`; the actual saved GDP report is `gdp_calibration_validation.md`.

## What the dated artifacts can and cannot support

| Evidence | Scope | Compatibility limitation |
|---|---|---|
| Item #12 [predictions](../results/backtest/gdp_vintages/predictions.csv), [manifest/report](../results/backtest/gdp_vintages/report.json) | 370 dates across 42 quarters; 361 strictly pre-release; 335 pre-release excluding COVID | Fits on changing training inputs, not the current production coefficient gate. Ten recorded dependency hashes differ from current files. |
| Item #13 [cadence predictions](../results/backtest/cadence/gdp/predictions.csv), [manifest/report](../results/backtest/cadence/gdp/report.json) | Same 370-date grid; dated coefficient-fit receipts | Eleven recorded dependency hashes differ. Simulation retains item #12 ensemble updating rather than historical production ensemble refits. |
| Item #13 [frozen-weight sensitivity](../results/backtest/cadence/gdp/frozen_weight_points.csv) | Recombines existing component points using released errors and frozen fit-date weights | Explicitly point-only; no corresponding component draws or valid replacement intervals. |
| Item #13 [interval assessment](../results/backtest/cadence/report.json) | Release-aware reconstructed interval-method comparison | Historical ensemble/calibrator states and workflow/cache incidents are unavailable; raw comparison uses 200 draws versus live 2,000. |

Hash changes include component configuration, bridge/ensemble/Kalman/HF behavior, input transformations and inference code; cadence evidence also differs in training/refit code. A hash difference alone does not quantify forecast impact, but prevents declaring the old result an unchanged-current-policy validation. The saved [integrity check](../results/backtest/cadence/integrity.json) records successful checks at creation time, not perpetual compatibility.

Of the cadence grid's 370 dates, 188 target the quarter the live engine would select from its calendar date. Requiring that target match, a weekday, strict pre-release timing and exclusion of COVID leaves **116 dates across 26 quarters**. Repeated observations within a quarter are not independent outcomes. The grid provides only month-3/post-quarter headline forecasts; it does not establish month-1/2 interval behavior. The later [HF research panel](../results/backtest/gdp_hf_causal/panel.csv) extends early-quarter coverage, but contains component baselines, not current headline ensemble probabilities/draws.

The locally configured `forecast_archive` contains **zero validated GDP receipts** when read through `shared.forecast_archive.iter_records(system='gdp')`. This is a local evidence limitation; it does not assert that no production forecasts exist elsewhere.

## Recommended rebuild contract

1. Freeze current model, configuration, source transformations, target selection, coefficient cadence, ensemble membership/weights, bootstrap settings and interval/probability methods. Stamp their hashes in the forecast and gate manifests; reject mismatches before treating a report as current evidence.
2. Rerun dated forecasts from the cached ALFRED inputs with current source contracts. Include early-quarter dates and the intended production target/emission schedule. State the strict-prior-date release approximation and any historical ensemble/cache assumptions explicitly.
3. Save forecast emission/cutoff, target quarter, first-release outcome and its release date, coefficient-fit identity, effective ensemble membership, raw probabilities/draws or their reproducible recipe, and interval provenance. Admit each scored error only after its outcome was released. Never replace frozen first-release outcomes with revised values.
4. Evaluate interval and probability gates separately on identical eligible cohorts. Report coverage with width/interval score, Brier skill against raw bootstrap and climatology, missing counts, and unique-quarter counts by horizon. State the cold-start/minimum-history and repeated-quarter sampling policies before comparing candidates.
5. Keep the legacy numerical result labeled **historical / current compatibility unverified**. Rebuilding its anonymous error list from an old CSV is not sufficient. A current-policy retrospective research gate is feasible; validating exact historical emailed bands requires deployment receipts and store versions not present locally.

No production calibration, forecast, cache or model was modified by this audit.
