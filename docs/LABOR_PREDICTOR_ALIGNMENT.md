# Labor predictor date alignment

Implemented locally on 2026-09-11, on top of training-policy commit `0ae780d`.
**User accepted the small point-accuracy regression on 2026-09-11.** The
correctness tests pass; the paired comparison does not establish an accuracy
improvement. Changes remain local and production is unchanged.

## Behavior

Monthly fitting and inference now share a calendar-month feature builder.
A lag of one for September requests August, regardless of missing dataframe
rows. Previously inference indexed the latest nonmissing observations, which
could apply an extra lag or silently collapse missing months. Forecasts also
respect the requested month when later rows are present.

Missing predictors carry forward causally for at most three months by default;
target autoregressive inputs carry at most one. Each predictor can override this
with `max_carry_months`, including zero to disable carrying. These are explicit
operational limits, not accuracy-optimized parameters. Training labels are never
filled. Feature audits record requested/source months, carry age, value, and
whether the input was observed, carried, missing, or recursively forecast.

The daily engine clips observation dates to the run date and inserts only claims
proxies into the current month. It no longer fills an entire synthetic monthly
row, including targets. Claims proxies use available current-month observations
or the last weekly reading; readings older than 21 days are not relabeled as
current-month proxies. Partial-month and last-week estimates are identified in
the saved signal audit with their source week. Weekly claims model lag logic is
otherwise unchanged.

Observation-date guards are not release-date guards: callers must supply data
actually available at the forecast time. Revised monthly caches cannot establish
historical release availability. Item #4 remains necessary for that validation.

The feature schema is stamped `labor-monthly-calendar-v1`. Old fitted bridge
models refuse inference and require refitting; any release must rebuild the
monthly model bundle. Existing uncertainty calibration is not validated for this
schema and must be reassessed before promotion.

## Paired accuracy diagnostic

Both versions use expanding training and identical forecast dates after 2022,
with only prior-month rows supplied. Inputs are the revised September 10 cached
snapshot retained for item #1. This is a one-month-ahead development diagnostic,
not a release-vintage or partial-month replay. Bias is forecast minus actual.

| Target / metric | Item #1 | Calendar alignment |
| --- | ---: | ---: |
| Payroll MAE, thousands (44 months) | 98.585 | 106.576 |
| Payroll RMSE, thousands | 116.668 | 125.304 |
| Payroll bias, thousands | -44.771 | -50.796 |
| Unemployment MAE, percentage points (43 months) | 0.387 | 0.411 |
| Unemployment RMSE, percentage points | 0.419 | 0.436 |
| Unemployment bias, percentage points | 0.386 | 0.411 |

Since 2025, payroll MAE also worsens (98.057K to 102.430K, 20 months), while
unemployment improves slightly (0.486 to 0.474 percentage points, 19 months).
Neither result supports promoting this as an accuracy improvement. We retain
the corrected semantics locally without tuning against this small comparison.
Release-vintage evaluation and calibration checks remain follow-up work; the
user accepted the point-accuracy tradeoff for now.

Reproduce from the repository with the item-1 snapshot inputs present:

```sh
PYTHONPATH=src .venv/bin/python -m labor.backtest.predictor_alignment
```

Inputs: `results/backtest/labor_training_policy/inputs/labor_monthly.csv` and
`weekly_hf.parquet` (local, not committed). The comparator loads baseline code
from git commit `0ae780d`; it does not overwrite production models.
Saved evidence: [summary](labor-validation/predictor_alignment_summary.json),
[paired forecasts](labor-validation/predictor_alignment_predictions.csv), and
[September 11 isolated smoke comparison](labor-validation/predictor_alignment_live_comparison.json).

## Verification

The full test suite passes: **399 tests**, with 14 dependency deprecation warnings.
Source compilation and whitespace checks also pass.

Eleven dedicated tests cover calendar gaps, fitting/inference parity, explicit
carry bounds, future-row exclusion, recursive dates, AR fallback, old-model
rejection, invalid periods/lags, empty frames, and partial/stale weekly inputs.
An isolated fit and daily-engine smoke test produced finite forecasts and a
serializable signal audit. On the September 11 snapshot, payroll changes from
137.014K to 136.594K and unemployment from 4.446% to 4.418%; claims are unchanged
at 205,265. These are operational checks, not realized accuracy results.

No production model, production signal, scheduled job, or email was changed.
