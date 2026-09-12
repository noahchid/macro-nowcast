# Labor ensemble learning

Item #7 implemented and tested locally on 2026-09-12. **Keep equal OLS/ridge
weights in production and collect adaptive shadow weights.** The learning
infrastructure is repaired, but the historical evidence does not support
activating adaptive weights automatically after twelve outcomes.

## What was broken and what changes

Monthly refits created a new ensemble with empty error queues. Daily receipts
archived the blended payroll forecast and feature audits, but not the individual
OLS/ridge forecasts or their weights. There are no existing local prospective
paired receipts to recover; retrospective replay errors are not production history.

Daily payroll receipts now include both component forecasts, effective weights,
policy, trailing-pair count, and shadow inverse-MSE weights. Each receipt also
preserves the dated scored history and the outcome/model/input snapshot hashes.
Monthly refits restore that history; daily runs rebuild it from validated receipts
and the saved model. Repeated runs cannot count the same economic month twice.
If a previous model is unreadable, a refit can rebuild history from receipts.

The scoring rule is deliberately explicit:

- Accept only observed runs whose emission date in New York matches their run
  date and whose target is that calendar month. Imported or backdated runs cannot
  seed production learning.
- Select the final observed target-month receipt strictly before release. Require
  both component forecasts to be finite. Do not fall back to an earlier forecast
  if the final receipt lacks a component.
- Score only after the release date, using payroll levels from the same initial
  release vintage to compute the first payroll change. Date-only release metadata
  does not establish intraday ordering.
- Freeze one scored pair per target month. Later revisions and repeated receipts
  do not overwrite it. Rebuild trailing twelve-pair queues from dated history.
- Record adaptive weights in shadow mode; the configured production blend remains
  50/50. A full twelve-pair window is necessary for adaptive calculation, but is
  not a promotion rule.

Existing PAYEMS vintages are reused. When the automatically refreshed monthly
payroll series contains a newer released target than that cache, a current-date
fetch-enabled run refreshes PAYEMS through the existing complete-history fetcher.
Validated output replaces the cache atomically; failed or truncated responses
preserve the old bytes. No-fetch and historical runs do not request data. A missing
forecast archive is a quiet cold start; unavailable/stale outcome data is explicit.
This adds a conditional payroll-vintage pull when needed, not a new daily data
source or a full daily vintage download.

One further ensemble issue is fixed: when only one child can forecast, its point
and bootstrap distribution now both use that available child. An unavailable
child can no longer contaminate the blended interval. Normal two-child behavior
and calibration remain unchanged.

## Paired release-vintage comparison

The experiment reuses preserved item #4 ALFRED snapshots, with models refitted at
four fixed horizons (28, 14, 7, 1 days before each release). It emits 368 dates
across 92 target months from 2019 onward: 366 complete pairs, two unavailable
pairs, zero fallback pairs. Equal forecasts exactly reproduce item #4 on all
176 overlapping dates, including its two missing forecasts.

Adaptive learning selects one final target-month grid forecast per released
outcome and uses only outcomes released strictly before the next forecast date.
This approximates the production target policy; a 7/14-day grid point is not the
actual last daily month-end receipt. Historical model-refit cadence is also not
reproduced. All methods are compared on common finite dates. No revised-data
calibration or unsupported interval estimates are attached to these forecasts.

Payroll MAE below is in **thousands of jobs**, against the initial release:

| Sample | Dates | Equal | Adaptive | Last known | Three-month mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019–2022, excluding March–June 2020 | 176 | 253.89 | 255.51 | 281.13 | 439.16 |
| 2019–2022, including pandemic stress | 192 | 863.42 | 907.49 | 1,234.79 | 1,249.14 |
| Since 2023, all horizons | 174 | 96.39 | 95.23 | 98.34 | 82.02 |
| Since 2023, target-month dates | 118 | 95.47 | 94.08 | 98.03 | 81.82 |
| Since 2025, all horizons | 78 | 85.32 | 85.35 | 89.04 | 76.98 |

Recent target-month RMSE improves from 118.63K to 117.53K under adaptive weighting,
and bias from −37.48K to −35.63K. The gain is small and reverses in development.
Development includes 49 equal-weight warmup dates. Ex-COVID scoring removes only
the March–June 2020 outcomes; subsequent recovery volatility and earlier pandemic
errors in learning windows remain visible.

A 5,000-draw paired month-cluster bootstrap gives a descriptive 90% interval of
**−3.42K to +0.71K** for adaptive-minus-equal MAE on recent target-month dates.
The development ex-COVID change is **+1.62K**, interval **+0.54K to +2.89K**.
The recent interval spans zero; the stress and development deterioration argue
against changing the default. These intervals do not correct for candidate
selection or dependence across adjacent months.

The three-month mean is a useful recent benchmark, but its development loss is
large. It is saved as a follow-up candidate for more robust payroll forecasting,
not promoted based on the recent period alone. Full horizon, bias, RMSE,
latest-vintage sensitivity and bootstrap results are in
[the saved report](labor-ensemble-validation/summary.json).

## Verification and release status

The full repository suite passes **512 tests** (14 existing dependency warnings).
Focused checks cover strict release/emission cutoffs, unique targets, frozen
first-release errors, runtime-history recovery after cache/model loss, refit and
serialization preservation, nonfinite pairs, quiet cold starts, atomic outcome
refresh failures, paired vintage levels, no-fetch behavior, and one-child
bootstrap consistency. An isolated live smoke confirms exact equal points and 2,000 bootstrap draws,
serialization, repeated scoring, refit persistence, and recovery from archived
runtime history. Its dated synthetic receipts exist only in a temporary directory.
The local monthly cache ends in May 2026 and correctly yields a missing September
forecast; the finite smoke uses an explicitly identified August cache already
available in `/Users/noahc/projects/macro-release`. Both inputs are fingerprinted;
this does not claim the stale local cache was refreshed. Existing cached models
and data are not overwritten by the validation workflow. No email is sent and no deployment is performed.

Reproduce the statistical experiment from the preserved item #4 input snapshots:

```sh
.venv/bin/python -m labor.backtest.ensemble_learning
.venv/bin/python -m labor.backtest.ensemble_live_smoke \
  --monthly /Users/noahc/projects/macro-release/data/processed/labor_monthly.csv
.venv/bin/python -m pytest -q
```

The source snapshot paths and hashes are retained in item #4's replay manifest;
this item's artifacts retain input/output/source fingerprints. Production history
starts with genuine future receipts after deployment, rather than being seeded
with these historical simulations. The next backlog item is #8, uncertainty
calibration by horizon.
