# Labor ensemble archive audit

Read-only source/data audit for item 7, 2026-09-12. No historical production forecasts were reconstructed or imported.

## Evidence

- `forecast_archive/` contains only its README: zero archived production receipts are available locally. There is no genuine historical OLS/ridge forecast pair to score prospectively.
- `src/labor/daily_update.py` archives the blended `labor_payrolls` MacroSignal and input/model/config snapshots. Its signal components currently contain `input_alignment`, including each child's predictor source dates, but do not contain each child's point forecast or weights used.
- `src/labor/models/ensemble_model.py` already retains `_last_ols_fc` and `_last_ridge_fc` after a forecast. These are the right emitted values to archive; recomputing children later from revised inputs would not be equivalent.
- `src/labor/monthly_update.py` creates a new `EnsembleNFPModel` at every refit and saves it in `labor_models.pkl`. That resets the two error deques. Production does not call `record_oos_error`; the existing caller is retrospective `src/labor/backtest/walk_forward.py`.
- `src/labor/data/release_outcomes.py::release_table` filters complete ALFRED change-event histories by the requested cutoff. Initial payroll changes use current and previous monthly payroll levels available at the same initial release vintage. This avoids subtracting a revised prior-month level from an unrevised current-month level.
- `results/backtest/labor_release_vintages/outcomes.csv`: 583 rows, including 92 payroll months; latest payroll reference August 2026, initial availability September 4, 2026. Manifest cutoff is September 11, 2026. Release precision is date-only, not an intraday publication timestamp.
- `results/backtest/labor_release_vintages/model_forecasts.csv`: 348 rows, including 176 payroll forecasts, all labeled `release_vintage_refit`. These are blended configured-model replays, not separate production OLS/ridge receipts.
- The ALFRED snapshots beneath `results/backtest/labor_release_vintages/inputs/vintages/` and associated replay manifests provide reproducible retrospective evidence. They cannot populate an `observed_run` ledger.

## Suggested durable schema

Keep forecast and outcome/error receipts separate and immutable. Pair OLS and ridge in one forecast receipt so unavailable children cannot create mismatched samples.

Forecast receipt fields: schema version; target and target period; actual emitted UTC timestamp; run date; provenance; original archive receipt ID; OLS forecast; ridge forecast; weights actually used; model snapshot hash; configuration hash; feature schema/version; and stable model-family identity. Model-family identity should reflect predictors/estimator/feature semantics, not an individual fitted-model hash, since every ordinary refit changes that hash.

Outcome/error receipt fields: selected forecast ID; initial release availability date or timestamp and precision; first-release payroll actual; actual units; outcome source and vintage snapshot hash; outcome retrieval/observation timestamp; scoring cutoff; OLS error and ridge error; and selection-policy version. Error sign should match scorecards: forecast minus actual. Retain corrected source outcomes as new explicit versions, never silently replace old evidence.

## Eligibility and duplicate policy

1. Production adaptive weights consume only genuine observed runs from the compatible model family. Imported signals and historical replays remain separate experiments.
2. Require both forecasts finite. Use the same selected pair and same first-release actual for both errors.
3. Select one pair per target month with a fixed policy, for example latest forecast date strictly before initial release, then earliest original run on that date. A fixed month-end cutoff is an alternative if a constant horizon is preferred. Never select the best-performing historical forecast.
4. Freeze the selected pair once its first release is eligible. Later backdated runs cannot displace it. Keep all daily receipts for separate horizon scorecards, but do not let 20 daily forecasts count as 20 independent payroll releases in weighting.
5. Actuals must be available at the scoring cutoff. With only release dates, conservatively exclude same-day forecast emissions and defer admitting the new outcome until the next date; permit same-day scoring only with separately verified publication timing.
6. Preserve outcome provenance. Never use the latest `labor_monthly.csv` payroll difference as a first-release actual. Require full vintage history: a cache truncated in `realtime_start` could misidentify a revision as the first release.
7. Rebuild trailing paired errors from eligible unique target-month ledger entries before daily prediction and after refit. Do not depend on transferring mutable queues between pickles. Keep equal weights until the configured minimum sample is reached; count economic months, not rows.
8. Persist receipts in git and snapshots in the established cache/artifact path. Existing 90-day artifact retention does not guarantee indefinite snapshot availability, although permanent content hashes retain an audit trail.

## Outstanding operational gaps

The daily pipeline needs an automatic first-release outcome ingestion/update path, not only the current manually generated research CSV. Cold-cache restoration must preserve the small forecast/error ledger independently from model pickles. Missing/stale release histories should leave weights unchanged with visible status, not infer an outcome from revised data. Because no genuine paired receipt history exists locally, accuracy comparisons for item 7 must start with separately labeled vintage replays; production learning begins only after deployment emits new paired forecasts.
