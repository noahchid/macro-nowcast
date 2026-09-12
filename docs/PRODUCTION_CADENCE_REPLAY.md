# Production cadence and interval-policy reconstruction

Item #13 compares the corrected models under refit-at-cutoff and reconstructed
production refit rules. All work is local and offline. It does not recreate
historical email reports: workflow incidents, intraday source arrival, deployed
code versions and historical calibration states were not fully archived.

## Actual schedule and refit gates

The weekday daily workflow runs the shared refit runner at 14:45 UTC before
forecasting. The monthly workflow adds a 15th-of-month opportunity at 14:00 UTC,
including weekends. Labor monthly models refit when the completed target history
changes or the month rolls, with fixed code/configuration and healthy bundles
assumed in this experiment. Claims also refits on Thursdays at 14:30 UTC and
when the full labor bundle refits; daily repair applies only to missing or
incompatible claims models. A 15th-only simulation would be incorrect.

GDP uses weekday/15th opportunities but retains coefficients until its quarterly
vintage/training signature changes. This signature includes historical target
revisions. Predictor-only changes refresh inference inputs without opening the
gate. Fit snapshots persist across quarters. Overlapping reference dates during
late-2025 delayed releases retrieve the last fit available at the requested date,
not the latest fit reached by the replay loop. Cold starts check every scheduled
opportunity until inputs are usable, then use the target-release event shortcut.

All snapshots exclude same-day releases. Successful production runs after the
8:30 ET window can use those releases, so the simulation is conservative at day
boundaries. Shared workflow locking/cache restoration does not establish which
historical refresh actually succeeded; no failures, manual runs or cache incidents
are invented.

## Comparable forecasts

Both refit policies use fresh, release-available inference inputs. Labor also
uses the production current-month claims-proxy rule. Existing fixed release
horizons and GDP weekly dates remain intact for paired coefficient comparisons.
They are not all dates/targets that production would emit: monthly labor and GDP
roll to the calendar month/quarter, and daily emails run on weekdays. Claims
normally targets the week after the latest available initial-claims observation.

The report therefore distinguishes the fixed diagnostic grid from a subset
matching both production's target and weekday. That subset still reflects the
strict prior-date availability convention, not proven intraday eligibility.
It is not a replacement for a complete daily emission-grid replay.

## Interval methods and missing provenance

Production monthly labor prefers its persisted pooled OOS calibrators, with a
30-error minimum and the shared volatility adjustment. Corrected claims rejects
legacy calibration and uses its residual bootstrap. GDP prefers pooled OOS
intervals over its conditional-disagreement band and bootstrap; GDP probabilities
still come from bootstrap samples. Its pooled calibrator accepts any nonempty
error pool, unlike labor's 30-error construction guard.

Legacy stores do not record when each version became available. Their append
helpers are not called automatically by production to ingest every new observed
forecast error. Reading today's store inside a past fold would therefore not
establish causal historical calibration.

The interval experiment instead reconstructs released errors from each cadence
policy's own forecasts, selecting one final intended production-comparable
receipt per target period before dropping failed forecasts. Errors must have
been released before the simulated calibration refresh; COVID exclusions and
production quantile/volatility methods are preserved. Claims retains bootstrap.
This is explicitly a method reconstruction, not deployment or a recreation of
historical store contents. Missing conditional EWMA/parameter history falls back
to raw bootstrap in this diagnostic. GDP's raw comparison retains the earlier
200-draw replay setting rather than claiming exact live 2,000-draw bands.

GDP's coefficient comparison retains item #12's ensemble update policy to
isolate coefficient cadence. A separate point-only sensitivity freezes inverse
MSE weights at refits, using all previously released replay rows and production
weight math. Production instead recomputes retrospective trajectories with its
then-current inputs; these are not identical histories. The sensitivity removes
interval columns because the component draws needed to rebuild them were not
saved. It is not presented as a calibrated distribution.

## Missing labor observations

The four historical monthly failures are the self lag1 feature for NFP and
unemployment on November 18 and December 12, 2025. The cached September releases
arrive November 20; payroll October/November values arrive December 16. The
cache contains no October 2025 unemployment observation. Bounded carries cannot
bridge these gaps without inventing data. Both cadence policies retain the same
failures. Fifteen claims forecasts exceed the six-week recursive limit during
that release gap and also remain missing.

## Results and decision

The labor run contains 4,664 predictions across 583 first releases from 2019
onward, split equally between cadence policies. GDP retains all 370 dates and
361 prerelease scores. The simulated GDP gate opens 137 times from its 2015
initialization; 85 distinct fits are used on the scored grid. Labor records
191 fits for each monthly model and 589 claims fits, including warm-up events.

Since-2023 paired MAE on dates matching both the simulated production target
and a weekday:

| Target | Refit at each cutoff / input change | Production gate | Dates / target periods |
| --- | ---: | ---: | ---: |
| GDP, percentage points | 1.337 | 1.331 | 44 / 10 |
| Initial claims, claims | 18,489 | 18,477 | 194 / 184 |
| Payroll change, thousands | 95.324 | 95.178 | 118 / 41 |
| Unemployment, percentage points | 0.2445 | 0.2447 | 118 / 41 |

These differences are too small to explain the models' larger errors. On the
entire fixed GDP prerelease grid, MAE is 2.558→2.561 overall,
1.5312→1.5306 excluding COVID and 1.444→1.438 since 2023. The frozen-weight
point sensitivity gives 1.419 since 2023 and 1.493 since 2025 versus 1.438 and
1.698 for the coefficient-cadence run. This is a reused development comparison
of a different weighting method, not a selection for production.

On the same comparable since-2023 dates, cadence raw-bootstrap 90% coverage is
81.4% for payrolls and 52.5% for unemployment. Reconstructing the pooled OOS
method gives 98.3% and 53.4%, respectively. Payroll mean width increases from
298K to 814K and its mean interval score worsens from 515 to 820; high coverage
does not establish a useful band. Unemployment mean width increases from 0.506
to 0.729 points without fixing undercoverage. GDP reconstructed coverage is
97.7% with 7.72-point mean width across only 44 dates/10 quarters. Claims keeps
its bootstrap policy (96.9% coverage, 93.8K mean width). Repeated target dates
are not independent calibration trials.

No model, weighting or calibration policy is promoted. Items #19/#21/#22 remain
accuracy/uncertainty blockers; #24 records the missing provenance and complete
emission-grid work. These results support treating refit frequency as a smaller
issue than model bias and uncertainty quality.

The full suite passes **683 tests**, with 14 existing dependency warnings.
Regression tests cover held coefficients with fresh inference, historical
revision gates, overlapping quarter grids, cold-start recovery, fixed weights,
release-causal error selection and missing comparison policies. Source and input
hash checks pass for both completed replays; `integrity.json` records them.

## Reproduction and evidence

```sh
PYTHONPATH=src .venv/bin/python -m labor.backtest.cadence_replay
PYTHONPATH=src .venv/bin/python -m gdp.backtest.vintage_replay --coefficient-cadence production_gate --output results/backtest/cadence/gdp
PYTHONPATH=src .venv/bin/python -m shared.cadence_report
PYTHONPATH=src .venv/bin/python -m gdp.backtest.cadence_weights --input results/backtest/cadence/gdp/predictions.csv --output results/backtest/cadence/gdp/frozen_weight_points.csv
```

Evidence lives under `results/backtest/cadence/`: dated fit receipts, prediction
rows, paired point/interval summaries, target/schedule eligibility, source hashes,
and the missing-feature diagnosis. Existing production inputs/bundles were not
refit or changed; no pipeline, email or deployment was run.
