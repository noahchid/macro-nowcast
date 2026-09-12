# Claims causal training and vintage evaluation

Item #11 is implemented and evaluated locally. No production refit, email or
deployment was run. Correcting the feature contract does **not** improve measured
accuracy; model selection and uncertainty follow-up #22 is a promotion blocker.

## Corrections

For target Saturday T, MA4 uses ICSA at T−7, T−14, T−21 and T−28 days. Previously
training included the target itself. Continued claims now uses T−14 or earlier:
T−7 continued claims is published alongside the target initial-claims release.
Self lags use exact calendar weeks, preserving internal gaps. Training respects
the configured 2010 start, and residuals use only the actual estimation sample.

Forecast requests identify a Saturday explicitly. The daily engine targets the
week after the latest available initial-claims observation, labels the report
with that date and archives it with feature diagnostics. It no longer uses the
wall-clock ISO week. Recursive research forecasts use only their own predictions,
up to six weeks; external predictors may carry at most 42 days, with every carry
recorded. Callers must supply a release-available data snapshot; an observation
date alone does not establish historical availability.

The `claims_calendar_causal_v1` feature version forces legacy bundles to refit
using current configuration. Failed upgrades withhold the forecast. Legacy
claims calibration cannot be reused for the corrected feature contract; monthly
calibrators remain available. Claims intervals are explicitly labeled in-sample
residual bootstrap until matching error-based calibration is validated.

Configured financial columns were absent from production claims fitting. The
yield-curve name and safe lags are corrected, but the new financial combination
remains a research candidate. Production retains its effective self/CCSA inputs
and records omitted predictors.

## Replay and results

The replay covers 609 first releases from 2015 through the cached August 29,
2026 target, at 28, 14, 7 and 1 days before release. Each cutoff uses strictly
earlier vintages and completed financial weeks. Models refit at every cutoff;
this is development evidence, not an exact simulation of production refit cadence.
Both old and corrected core comparisons use the 2010 training floor. The old
model is a contaminated comparator, not a valid benchmark for training skill.

Matched since-2023 MAE, thousands of claims:

| Days before release | Old core | Corrected core | Last known | Prior four-week mean | Paired releases |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.2 | 19.5 | 9.5 | 9.9 | 189 |
| 7 | 15.2 | 28.4 | 12.0 | 11.2 | 188 |
| 14 | 14.5 | 37.3 | 13.0 | 11.7 | 187 |
| 28 | 16.9 | 56.4 | 13.6 | 13.1 | 185 |

The corrected core produces 2,421 of 2,436 requested forecasts. The 15 missing
cases exceed the six-week recursive limit during the late-2025 release gap:
the last available cached target remains September 20 for those cutoffs.
Saved scorecards retain these cases rather than imputing a successful forecast.
The corrected core also emits nine negative predictions across the full stress
sample (old model: four); no retrospective clipping is applied. Longer-horizon
recent bias is strongly upward. Raw 90% residual-bootstrap coverage since 2023
is 94.7% at one day but only 34.1% at 28 days; mean width is about 92.5K at both
horizons. These terminal-residual bands do not model recursive uncertainty.

The financial candidate adds BBB spread, VIX and the 10y–2y yield curve. Its
BBB vintage observations begin only in September 2023, so eligibility requires
at least 52 complete training weeks and all three predictors. Only 386 forecasts
qualify and are finite. On the 100 common one-day targets, MAE is 9.1K versus
9.4K last-known and 20.1K corrected core. This is not an isolated financial-input
gain: the candidate also has a much shorter training sample. Its raw one-day
90% interval coverage is only 80%. No financial policy is promoted.

## Evidence and validation

The full test suite passes: 636 tests, with 14 existing dependency warnings.
Regression tests cover target perturbations, same-release CCSA, calendar gaps,
recursive inputs, bounded horizons, failed refits, calibration compatibility,
explicit report/archive targets and vintage cutoff/cohort selection.

Evidence is under `results/backtest/claims_causal/`: `report.json` records source
hashes, coverage and status counts; `predictions.csv` retains every forecast and
feature audit; `summary.csv` and `paired_summary.csv` contain errors, bias,
coverage and common-cohort comparisons. Source snapshots preserve both model
implementations. Experimental financial caches live only in that directory;
ICSA/CCSA caches were read without mutation. The replay asserts unchanged input
and corrected-model source hashes before completing.

An isolated fit on copies of current production inputs forecasts 209,625 claims
for the week ending September 12, using 871 training observations and exact
calendar matches for all five core features. Production input, bundle and config
hashes remain unchanged; details are in `production_copy_smoke.json`. Withholding
a failed forecast removes its canonical signal file so an earlier same-day value
cannot survive as current; immutable historical receipts are preserved.

Reproduce offline with:

```sh
PYTHONPATH=src .venv/bin/python -m labor.backtest.claims_causal
PYTHONPATH=src .venv/bin/python results/backtest/claims_causal/postprocess_audit.py
```

Items #12 and #13 still address GDP vintage completeness and production-cadence
fidelity. Item #22 addresses claims selection, financial wiring and uncertainty;
the existing GDP promotion blocker #21 remains in force.
