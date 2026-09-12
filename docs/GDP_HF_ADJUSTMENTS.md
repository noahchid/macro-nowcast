# GDP high-frequency adjustments

Item #6, evaluated locally on 2026-09-12. No production model, email, or deployment
is changed by these experiments. The layer reuses existing daily/weekly inputs.

## Experiment design

The baseline is the selected actual-release component model from item #5.
Four policies share the same expanding replay, first-release GDP outcomes,
weekly reference dates, bootstrap seed, and input snapshots:

- Baseline: existing component adjustments at full strength.
- Off: remove the entire adjustment layer.
- Half: multiply each raw adjustment by 0.5 before the existing safety cap.
- Selective: disable trade and nonresidential investment adjustments; retain
  goods, services, and residential adjustments at their existing strength.

The selective candidate follows component diagnostics: trade and nonresidential
adjustments worsen weighted component MAE in both the development period and
since 2023; goods and services help in both. Recent data informed this choice,
so the recent period is a diagnostic split, **not an untouched holdout**.
The full replay relearns ensemble weights from earlier released outcomes;
headline effects are not estimated by simply subtracting component adjustments.

All scores exclude reference dates on or after the advance release. Historical
predictors/components remain revised observations with approximate publication
lags. Component errors use revised outcomes and approximate fixed GDP weights.
These are development comparisons, not prospective or complete vintage evidence.

## Results and decision

**Retain the baseline adjustment policy.** Each experiment emits 370 forecasts
across 42 quarters; the predictive comparison includes 361 pre-release dates,
335 outside COVID and 128 since 2023. Baseline points, intervals, and applied HF
adjustments exactly reproduce item #5 on all 370 dates.

| Headline metric | Baseline retained | Off | Half | Selective |
| --- | ---: | ---: | ---: | ---: |
| Non-COVID MAE | 1.4966 | 1.5276 | 1.5088 | 1.5015 |
| Non-COVID RMSE | 2.0349 | 2.0721 | 2.0473 | 2.0401 |
| Non-COVID bias | −0.2762 | −0.3018 | −0.2925 | −0.2929 |
| Development non-COVID MAE | 1.7206 | 1.7384 | 1.7228 | 1.7289 |
| Since-2023 MAE | 1.1344 | 1.1867 | 1.1627 | 1.1337 |
| Since-2023 bias | −0.4528 | −0.5430 | −0.5054 | −0.4838 |
| Last forecast per non-COVID quarter MAE | 1.4897 | 1.5027 | 1.4910 | 1.4822 |
| All-history MAE including COVID | 2.4553 | 2.4892 | 2.4672 | 2.4612 |

Selective disabling helps the final forecast per quarter, but its recent mean
improvement is only 0.0007 points; broader MAE/RMSE and downward bias worsen.
Component improvements do not ensure better headline errors because component
errors offset each other and ensemble weights change. Half-strength and off
perform worse in both development and recent periods.

Paired quarter-bootstrap 90% intervals for non-COVID MAE changes versus baseline
are −0.0013 to +0.0625 (off), −0.0032 to +0.0268 (half), and −0.0134 to +0.0205
(selective), with 5,000 draws across 39 quarters. They span zero and do not correct
for model selection, revised inputs, or dependence between adjacent quarters.
No new accuracy gain is claimed.

Existing conditional interval coverage outside COVID is 92.8% for baseline,
87.5% off, 88.1% half, and 86.9% selective, with mean widths 8.51, 8.53, 8.45,
and 8.48 points. Baseline all-history coverage is 87.3%, below nominal 90%.
These remain descriptive: the conditional interval replay uses prior-quarter
outcomes rather than explicit outcome-release cutoffs. Its sensitivity and
release-timing correction belong to item #8. No calibration code was changed.
All samples, horizons, bootstrap bands, and missingness counts are retained in
[the comparison report](gdp-hf-validation/experiment_summary.json).

## Residential cap diagnosis

Residential adjustments hit the 1.5-point component-growth cap on 95/207
non-COVID development dates (45.9%) and 57/128 dates since 2023 (44.5%).
With the configured residential share of 0.04, the capped GDP contribution is
only 0.06 percentage points. The cap remains unchanged.

An isolated reconstruction reproduces all 361 pre-release residential adjustments.
Recently the yield-curve feature contributes approximately −2.137 residential
growth points on average, partly offset by +0.334 from financial conditions.
The average absolute raw adjustment is 1.814 points, with a maximum of 6.095.
This is a fitted statistical residual relationship, not a causal estimate of
what interest rates do to housing. Residential adjustment improves development
weighted MAE by 0.0122 GDP points but worsens recent MAE by 0.0026.

![Residential raw and applied adjustment](gdp-hf-validation/diagnosis/residential_cap.png)

## Implementation and operations

HF policy is loaded from `daily_sources.yaml` during both replay and quarterly
fitting and serialized with the fitted model. Daily inference uses that saved
policy; older model states retain their original full-strength behavior until
refit. Explicit component scales must be finite and between zero and one.
Scaling occurs before clipping. Disabled components retain diagnostic signals
but do not claim an applied daily adjustment.

Daily results, immutable forecast receipts, and replay rows retain each feature's
contribution, raw sum, scaled sum, applied adjustment, clipping status, and skipped
features. Cap warnings identify the raw and applied sizes and largest feature.
Missing/nonfinite prediction inputs cannot contaminate an otherwise finite
adjustment; nonfinite training observations are excluded. Quarterly percent
changes explicitly disable missing-level filling; cached features match exactly. Diagnostics reset each
run. No additional source pulls are needed.

The prior documentation claimed the residual regression could only help and was
automatically skill-gated. Neither claim described the code. The model fits
in-sample bridge residuals and has no automatic per-component acceptance gate;
ensemble downweighting is not a substitute for one. The documentation now states
these limits explicitly.

## Verification and reproduction

The full repository suite passes **468 tests** (14 existing matplotlib dependency
warnings). Tests cover raw/scaled/clipped accounting, disabled components,
nonfinite inputs, missing quarters, backward-compatible model states, diagnostic
reset, and comparison-grid/target rejection. An isolated live smoke refits the
seven selected bridge models in memory, exercises the goods/trade release
fallbacks, and verifies exact serialization roundtrips for points and 2,000
bootstrap draws. It uses cached HF coefficients for operational checks only.
Input/model/config hashes remain unchanged; no model or signal is saved.

Evidence is committed under [gdp-hf-validation](gdp-hf-validation/experiment_summary.json),
including four trajectories/manifests, candidate configs, residential reconstruction,
and the live smoke. Reproduce from repository root:

```sh
.venv/bin/python -m gdp.backtest.nowcast_trajectory --start 2016-01-01 \
  --advance-path results/backtest/release_scorecards/gdp_advance_refreshed.csv \
  --daily-config docs/gdp-hf-validation/baseline_config.yaml --out gdp_hf/baseline.csv
# Repeat with half_config/selective_config and corresponding output names.
# For off.csv use baseline_config and add --no-hf.
.venv/bin/python -m gdp.backtest.hf_experiment_report
.venv/bin/python -m gdp.backtest.hf_diagnosis
.venv/bin/python -m gdp.backtest.hf_live_smoke
.venv/bin/python -m pytest -q
```

Changes remain local on `improve/gdp-hf-adjustments`. Existing production behavior
is retained; the new diagnostics and guards await the eventual combined release.
