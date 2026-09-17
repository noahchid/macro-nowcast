# Claims model selection and uncertainty — item 22

Evaluated locally September 16, 2026. A two-year rolling fit substantially improves
recent accuracy but fails badly during the 2020 shock. Financial predictors do
not improve on a core model trained on identical weeks. No candidate is promoted;
recursive stability and prospective baseline validation remain required.

## Controlled comparison

Run `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m labor.backtest.claims_selection`.
The command reuses the item 11 grid: 609 first-release target weeks and four
cutoffs (28/14/7/1 days before release), totaling 2,436 forecast dates. It verifies
the original vintage input hashes and corrected ClaimsModel source before using
archived core/baseline forecasts. New fits use the same cutoff snapshots and
current causal prior-week feature rules. All source/input hashes are checked
again after evaluation. No production state is written.

Candidates: corrected expanding core, last-known claims, four-week mean,
104- and 260-calendar-week core fits, a fixed 75% core/25% last-known blend,
and a zero floor on the final corrected-core forecast. Rolling fits retain
prior-week feature context but estimate coefficients only within their selected
calendar window. They refit at every forecast cutoff, as in the source research
replay, rather than reconstructing historical production refit cadence.

The financial comparison separately fits core and core-plus-BBB/VIX/yield-curve
models on **identical complete training weeks**, requiring at least 52. Dates,
training-row counts and sample hashes are recorded. This isolates added features
from the short sample that confounded the earlier financial comparison.

All point comparisons use common finite dates within their cohort. Core models
produce 2,421 forecasts, retaining the 15 unsupported long-recursion cases around
the late-2025 release gap. Both financial controls produce 386 forecasts. The
baselines cover all 2,436 dates, but do not gain an easier scoring cohort.

## Recent accuracy and bias

MAE in **thousands of claims**, since 2023. The one-day cohort has 189 target weeks;
the 28-day cohort has 185. All intermediate horizons, RMSE and bias are saved.

| Policy | 1 day | 28 days |
|---|---:|---:|
| Corrected expanding core | 19.48 | 56.42 |
| Last-known claims | 9.46 | 13.55 |
| Four-week mean | 9.90 | 13.07 |
| Rolling 104 weeks | 8.88 | 12.79 |
| Rolling 260 weeks | 16.48 | 86.17 |
| 25% last-known blend | 16.12 | 42.32 |
| Nonnegative expanding core | 19.48 | 56.42 |

At 28 days, recent bias falls from +56.41K for expanding core to +0.81K for the
two-year fit. Since 2025, one-day rolling-104 MAE is 8.61K versus 20.55K core and
9.24K last-known. At 28 days it is 12.40K, while the four-week mean is better at
11.73K. Shorter estimation windows help recent behavior, but that alone does not
establish robustness.

## Stress behavior blocks promotion

The rolling models can become numerically extreme during recursive extrapolation.
The largest rolling-104 forecast is **14.82 trillion claims**, for April 25, 2020
at the 28-day cutoff, with no fallback flagged. The corresponding largest expanding
core forecast is 536.27 million. These are finite mathematical outputs but unusable
economic forecasts; they are retained in the score rather than hidden by trimming.
The rolling-260 model also explodes. Successful OLS fitting does not establish
stable multistep dynamics.

Across all years, one-day rolling-104 MAE is 205.08K versus 72.88K core and 33.63K
last-known. Even excluding 2020, its 28-day MAE is 49.70K versus 38.95K core and
19.54K last-known. Thus the recent winner loses on broader history too.

The zero-floor policy removes the expanding core's nine negative forecasts. Its
all-period one-day MAE falls from 72.88K to 66.56K, but it leaves positive explosions
intact and has no effect on recent scores. It clips only the final point, not
intermediate recursive values or predictive distributions. Do not treat this as a
complete stability or uncertainty solution. Item 32 tracks causal stability rules,
regularization/direct-horizon alternatives and baseline fallback validation.

## Financial inputs after controlling the training sample

| Common-sample policy | 1-day MAE, K (100 weeks) | 28-day MAE, K (92 weeks) |
|---|---:|---:|
| Matched core | 8.57 | 12.60 |
| Matched financial | 9.10 | 14.36 |
| Last-known | 9.41 | 13.03 |

Financial predictors worsen the matched comparison at both horizons. The earlier
financial advantage over the long-history core cannot be attributed to the added
inputs; the shorter estimation sample explains much of that apparent gain.
Since 2025, the matched core likewise beats the financial model (8.47K versus
8.91K at one day, 11.61K versus 13.20K at 28 days).

The configured daily sources are BBB spread `BAMLC0A4CBBB`, VIX `VIXCLS`, and
yield curve `T10Y2Y`. Daily collection exists, but production claims fitting still
uses the weekly claims panel rather than these experimental joins. The research
BBB archive begins September 12, 2023; the other two archives begin January 2002.
More current-cache history is not evidence of historical availability. Before any
wiring, require validated complete release archives (#23), source identities,
source-specific freshness/failed-refresh receipts, completed-week aggregation,
matched training/inference joins and a new fitted feature version. Preserve the
existing strict-prior-cutoff and bounded carry rules. No financial join is enabled
by this experiment.

## Horizon uncertainty rebuilt from matching errors

Each candidate receives empirical signed-error 90% bands from at most 52 prior
released errors at the same horizon, requiring 26 distinct weeks. Errors are
`actual − forecast`; their quantiles are added to the current point. Same-day
releases, current-target outcomes and future errors are excluded. Intervals use
a common finite cohort across all candidate bands and the saved core bootstrap.

Since 2023 at 28 days, matching-error calibration improves core coverage from
34.1% to 88.6%, reduces width from 92.57K to 66.36K, and improves interval score
from 357.70K to 83.98K. This mostly addresses systematic recursive bias, without
making the underlying point model accurate. At one day, coverage falls from
94.7% to 87.3%; width narrows from 92.51K to 73.88K and interval score is slightly
worse (105.46K to 105.65K). The policy is not a universal improvement.

The four-week baseline's calibrated bands cover 90.5% at one day and 89.7% at
28 days, with widths 41.00K and 57.30K respectively. Rolling-104 bands cover only
86.8% and 84.3%. No band is promoted or transferred to threshold probabilities.
Weekly errors and overlapping horizons are dependent; empirical quantiles do not
guarantee coverage under regime changes.

## Evidence and validation

`results/backtest/claims_selection/` contains compressed forecast and interval
rows, common-cohort summaries and source/input hashes. This is reused development
data with older archive limitations, not an independent holdout, observed forecast
receipts or a validated production-cadence replay. Sample selection does not repair
missing historical vintages. All current production models and calibrators remain
unchanged.

**819 tests passed**, including exact financial training-sample matching, insufficient
sample withholding, release-date exclusion, horizon isolation and residual signs.
No network pull, production refit, email or deployment was performed. Follow-through
is #32, coordinated with #23/#24; the leakage repair remains intact.
