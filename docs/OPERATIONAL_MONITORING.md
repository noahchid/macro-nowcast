# Operational monitoring and recovery

Item #9 is implemented locally. This is an infrastructure change, not a claimed
forecast-accuracy improvement. No production pipeline, email, or real model refit
was run for validation.

## Daily monitoring

The combined daily runner writes an operational JSON report and an immutable,
content-addressed receipt under `forecast_archive/operations/<run-date>/`. It
captures model/input files and refit receipts using the existing snapshot store.
Source and model notices enter the existing report warnings; a monitor failure
leaves the surviving forecast systems reportable and emits an explicit warning.

Source checks inspect each configured series' own finite observations, rather
than the last row of a multi-series cache. Monthly/quarterly reference periods
have conservative publication allowances; weekly claims reuse existing grace
rules, and daily inputs allow business-day slack. Deadlines are estimates unless
an official deadline is explicitly supplied, and do not implement a full holiday
calendar. Reaching a new day does not make the latest released GDP quarter stale.
Unreadable and missing caches remain distinct from overdue observations.

GDP missing components, release-proxy fallbacks, missing headline models, and HF
caps are recorded. Existing GDP cap warnings remain in place. Payroll child-model
fallbacks are surfaced. Latest genuine forecast snapshots are checked for missing
or corrupt blobs. Snapshot receipts are committed by the workflow, but exact blob
retention uses the cache and permanent GitHub Release assets (`docs/OPERATIONS.md`).

The read-only production-cache audit found 118 of 120 source checks healthy.
It found stale, unused ZORI data and electricity whose original
monthly dates were lost during daily forward-filling. ZORI remains in the full
inventory as ancillary, without a prominent active-model warning. Electricity
freshness is explicitly unknown. These ingestion fixes are follow-up #20; see
[the source audit](../results/backtest/operations/source_health_audit.md).

## Bias monitoring

Only genuinely observed, timezone-aware, pre-release forecast receipts count.
Restated/replayed forecasts do not count. Each target period contributes its
latest pre-release forecast once, compared with the cached first release; release
day itself is excluded because date-only outcomes cannot establish intraday order.

For GDP, payrolls, unemployment and claims, inspect the latest 12 released target
periods, requiring at least eight. Alert when at least 75% of errors have the same
sign and absolute mean error exceeds both half the MAE and a practical floor
(0.5 GDP percentage points, 50 thousand payrolls, 0.15 unemployment percentage
points, or 20,000 claims). These are operational heuristics, not statistical
significance tests. Inflation first-release bias is not covered by this monitor.
There is not yet sufficient observed receipt history; synthetic tests validate
selection and alert logic, not live forecast accuracy.

## Refresh, refit and recovery

Shared source refresh still runs before refit decisions. Labor and inflation
receipts distinguish fitting from routine predictor refresh: calendar cadence,
new/revised completed target history, changed code/configuration/runtime, missing
or unhealthy models, invalid receipts and `--force` request fitting. GDP retains
its existing release-vintage gate. Receipts are published atomically only after a
successful healthy refit. Missing receipts cause an initial fit after rollout.
Skipping a fit still rebuilds cached claims features, external inputs and inflation
residuals needed for prediction. Labor checks fitted monthly state separately from
weekly claims and daily ensemble-history updates; full bundle hashes remain in the
audit, while claims-only rewrites do not force a payroll refit.

Model saves now use an atomic temporary-file replacement, including GDP and
inflation serializers, so a failed serialization cannot truncate the prior bundle.
Production health checks verify fitted required model structures and all seven
expected signal files, including date and system identity. Claims retains its
separate daily recovery path rather than becoming a monthly refit prerequisite.

## Replay provenance

GDP trajectory rows record failed bridge fits, factor/Kalman fit status, and
forecast degradations; manifests include input, code and output hashes. Scorecard
builds reject a mismatching trajectory checksum. Legacy files without manifests
remain usable but explicitly unverified. Scorecard manifests preserve source
hashes before writing outputs, and hash the resulting scored artifacts separately.

## Validation

The full suite passes: **589 tests**, with 14 existing dependency deprecation
warnings. Isolated cached-data checks cover source publication grace,
missing/corrupt artifacts, observed-only bias selection, atomic save failures,
refit skip/repair decisions, and trajectory checksum mismatch. Read-only production
cache inspection is not a live ingestion test. Saved evidence is under
`results/backtest/operations/`. Forecast/calibration policies remain unchanged;
the previously identified inflation Brier gate failures remain open under #19.

## Interpreting and repairing alerts

- **Overdue source:** inspect the series and estimated deadline in the operations
  JSON, then the provider/refresh log. Normal daily source refresh still runs;
  repeatedly refitting against the same cache cannot repair missing releases.
- **Missing or unhealthy model:** the next refit assessment requests repair.
  A manual `python src/runner/refit.py --systems labor --force` (substitute the
  relevant system) bypasses the gate while retaining health verification.
- **Missing snapshot:** restore the exact checksum-addressed blob from a retained
  run artifact. A newly fetched/revised series cannot substitute for that snapshot.
- **Observed bias:** inspect release-level receipts and outcomes before changing
  parameters. The warning is a review trigger, not an automatic model promotion.
- **Unverifiable source dates:** repair ingestion metadata; do not label carried
  daily values as fresh original observations.

Durable S3-compatible retention and checksum-verified recovery are implemented
locally under #14; activation still needs a destination and verified upload/recovery
drill. See [durable archive setup and limits](DURABLE_FORECAST_ARCHIVE.md).
