# GDP government fallback validation — item 25

Completed local research on 2026-09-17. No model or fallback is promoted. No
production configuration, serialized bundle, source cache, deployment or email
was changed. The experiment reuses the existing verified ALFRED cache.

## Comparison design

The component screen covers **361 prerelease dates across 42 quarters**, from
2016-Q1 through 2026-Q2. All features and training targets come from release
vintages strictly before each forecast date. First-release government growth is
QoQ SAAR computed from current/prior GCEC1 real levels in the first target-quarter
release vintage. Targets at or after the forecast quarter are masked during fits.

The primary bridge uses native quarterly FGEXPND growth, government employment
and lagged government growth. Three backups are tested only when the primary
fiscal feature cannot be supplied: employment/AR, employment/lagged fiscal/AR,
and AR alone. The lagged-fiscal backup explicitly uses the previous-quarter
fiscal change with at most one additional quarter of carry. It does not silently
allow unlimited stale inputs. FGEXPND is federal current expenditure, not the
real total-government consumption/investment target; its predictive utility
must be tested rather than assumed.

Simple baselines include zero growth, the previous quarter, four-quarter mean,
and bounded last-released/mean variants. Calendar holes remain missing. Bounded
variants allow the last observation to be at most two quarters behind the target,
matching the maximum age of the bridge's carried AR input; their means require
four contiguous finite quarters. The extra bounded variants were added during
this development screen and are not untouched validation candidates.

Scoring reports available rows, paired-primary rows, and newly filled holes
separately, with MAE/RMSE/bias and quarter-balanced MAE. Repeated forecast dates
are not independent economic outcomes. Full and current-quarter subsets are
saved separately; 188 of the component dates match the production current target.
The 2018-Q4/2019-Q1 and 2025-Q4 windows are stress screens, not causal estimates
of shutdown effects.

## Component findings

Only three dates lack a primary forecast: December 3, 10 and 17, 2025. They all
forecast 2025-Q4, whose first-release government growth was −5.124%.

| Policy | MAE on the three missing-input dates |
|---|---:|
| Employment/AR backup | 5.955 pp |
| Lagged-fiscal backup | 5.331 pp |
| AR backup | 5.744 pp |
| Zero growth | 5.124 pp |
| Bounded last-released growth | 5.029 pp |
| Bounded four-quarter mean | 7.040 pp |

The lagged fiscal input improves the tested backup, but does not beat simple
baselines on this one event. The other 358 component predictions are unchanged
by every backup policy. Broad available-row averages must not be interpreted as
matched-denominator gains when a candidate fills previously missing rows.

On the 358 common primary dates, the primary bridge MAE is **3.450 pp**, versus
**2.030 pp** for the four-quarter mean. This advantage is not uniform: since 2023
their MAEs are 2.193 and 2.196 pp respectively. In the 2018-Q4/2019-Q1 screen,
the primary bridge is 1.347 pp versus 1.419 for the mean. In 2020, however, the
primary reaches **16.445 pp** versus 2.691 for the mean. One September 2020
forecast is +27.929% against a −4.467% first release. This identifies a broader
primary-model robustness problem, not merely missing-fiscal-input handling.
The source of that extrapolation needs a separate feature/fit diagnosis.

## Fiscal availability contract

All experiments use actual archived release dates and native quarterly growth.
The latest fiscal reference observation already available in the snapshot would
be withheld by the approximate quarter-end-plus-120-day rule on **333 of 361**
forecast dates. This is an availability discrepancy, not a measured forecast
accuracy gain from replacing that rule. The approximate path cannot be treated
as a release-causal scorecard; changing it to a shorter universal lag would not
establish historical availability either. Missing observations/releases remain
explicit under the vintage path.

## Full headline refit

The full bridge, factor, Kalman and HF ensemble was refit separately for the
primary, employment/AR-backup and lagged-fiscal-backup policies under the current
native-frequency contract. The fixed screen chooses dates nearest 45 and 14 days
before release for every quarter, plus the three previously identified holes:
**87 dates** total. There are **42 current-quarter dates**, reported separately.
The experiment uses input-change refits, the existing ensemble learning rule,
500 residual-bootstrap draws and seed 42. It is not a reconstruction of archived
production coefficients, calibrated intervals or every weekday email.

| Policy | Headline MAE: all 87 dates | MAE: 42 current-quarter dates |
|---|---:|---:|
| Primary | 2.5228 pp | 2.5504 pp |
| Employment/AR backup | 2.5186 pp | 2.5418 pp |
| Lagged-fiscal backup | 2.5175 pp | 2.5394 pp |

Only the three December dates change. The primary headline forecasts there are
2.726%, 2.625% and 2.510%; the lagged-fiscal backup produces 2.539%, 2.462% and
2.398%, against first-release headline growth of 1.4%. All other headline points
and intervals agree within 1e-10 in the paired check.

The primary intervals are missing on those three dates; both backups supply
finite bands containing the realized outcome. Three forecasts of one outcome
do not validate interval reliability. On the **84 common interval dates**,
all policies have identical 88.1% coverage, 9.172 pp mean width and 20.118 mean
interval score. On 39 common current-target dates, coverage is 89.7%. The existing
shock weakness remains: the six paired 2020-Q1–Q3 dates have just 16.7% coverage.
Probabilities and the live overriding OOS calibration were not evaluated or
changed. Full daily/versioned validation remains #34.

## Reproduction and next work

```
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m gdp.backtest.government_validation --headline
```

Artifacts are in `results/backtest/government_validation/`: predictions, feature
and fiscal-availability audits, paired scores, input hashes and source hashes.
`executed_initial_source.py` retains the initial script used for the full ensemble
run; the bounded component baselines were then screened with the updated source.
`government_report` reproduces the final current-target and availability summaries.
No new fiscal dataset was downloaded or treated as historically known.

**839 tests pass**, including new tests for bounded fiscal carry, missing-calendar
baselines, target/future-value isolation, and separate scoring of filled holes.
The existing source-frequency and release-fallback tests also pass.

Item 35 tracks stronger government-model validation: diagnose the primary's shock
extrapolations, test conservative baselines or gates on untouched events and full
headline uncertainty, and assess source-specific fiscal/public-construction or
employment detail with genuine publication vintages and correct GDP mapping.
Do not promote a fallback based on the three correlated 2025-Q4 rows or silently
substitute total expenditures for the real government GDP target.

## Item 35: shock diagnosis and robustness screen

### Diagnosis (2026-09-30)

The September 2, 2020 forecast of 2020-Q3 government growth (+27.93% against a
−4.47% first release) decomposes exactly into the fitted terms.

| Term | Coefficient | 2020-Q3 input | Contribution |
|---|---:|---:|---:|
| Federal current expenditure growth, carried from Q2 | 0.196 | +86.13% | +16.8 pp |
| Government employment, monthly change | 6.96 | +1.41% | +9.8 pp |
| Lagged government growth | 0.45 | 2.78% | +1.3 pp |

**Amendment (same day, before any candidate ran):** an earlier version of this
paragraph said the fit excluded 2020 and quoted rounded ranges. Both were wrong.
`exclude_quarters` filters residuals only; the regression itself includes 2020-Q2,
so this fit (61 quarters, 2005-Q2 to 2020-Q2) spans federal expenditure growth
−5.26% to +86.13% and employment change −2.09% to +0.34% per month (−5.26% to
+11.28% and −0.73% to +0.34% without the 2020 quarters). The carried +86.13% is
therefore inside the training range, an extreme leverage point rather than an
extrapolation; the employment rebound (+1.41%) is outside it. FGEXPND is
federal current expenditure including transfers; the CARES Act spike was transfers,
which are not government consumption or investment in GDP.

### Pre-registered candidates and rule (written before they ran)

Same 361-date component grid, vintages and first-release labels as item 25:

| Candidate | Definition |
|---|---|
| `clip` | Clip each exogenous input to the min/max of that fit's own training sample |
|  | (In 2020-Q3 this binds on employment only, as federal expenditure is in range.) |
| `range_gate` | If any exogenous input is outside its training min/max, use the bounded four-quarter mean (`released_mean4_bounded`) |
| `no_fiscal` | Primary specification without the federal-expenditure predictor |

Headline effect uses the fixed-weight replacement method from #26/#31 on the
replay grid (bridge weight × government share × change).

**Rule.** `clip` and `range_gate` are safeguards: each is eligible for production
only if it leaves every in-range date unchanged, lowers government MAE on the
out-of-range dates and does not raise headline MAE over all dates or since 2023.
`no_fiscal` changes the specification on every date; it stays research-only here
regardless of result (item 25: no promotion from a development screen alone), and
is reported for all windows (all, excluding 2020, 2020, since 2023).

### Result (run 2026-09-30): safeguards fix the component, worsen headline; not promoted

`PYTHONPATH=src .venv/bin/python -m gdp.backtest.government_robustness`
(outputs in `results/backtest/government_validation/robustness/`, including
`decision.json`). 19 dates have an out-of-range input (2020-Q2, 2020-Q3, 2021-Q3),
all from the employment change; the screen's primary forecast equals the replay's
government forecast on every date.

| Government MAE, pp | primary | clip | range_gate | no_fiscal |
|---|---:|---:|---:|---:|
| 2020 | 16.445 | 11.035 | 4.516 | 8.656 |
| Out-of-range dates (19) | 24.593 | 14.866 | 3.236 | 14.454 |
| Excluding 2020 | 2.086 | 2.084 | 2.086 | 2.129 |
| Since 2023 | 2.193 | 2.193 | 2.193 | 2.450 |

| Headline MAE, pp | current/primary | clip | range_gate | no_fiscal |
|---|---:|---:|---:|---:|
| All dates (361) | 2.568 | 2.596 | 2.630 | 2.590 |
| 2020 | 12.786 | 13.085 | 13.445 | 12.989 |
| Excluding 2020 | 1.495 | 1.495 | 1.495 | 1.499 |
| Since 2023 | 1.446 | 1.446 | 1.446 | 1.457 |

Both safeguards leave every in-range date unchanged and sharply improve the
government forecast where they bind, but headline MAE rises over all dates, so
neither meets the pre-registered rule. In the 2020 rebound the rest of the model
under-forecast badly (2020-Q3 first release +33.1%), and the government overshoot
partly offset it; correcting government removes that accidental offset. The
honest remedy is shock robustness across components, not a government-only gate.
`no_fiscal` is worse since 2023 and remains research-only.

Not pursued here: new archival public-construction, government-employment detail
or monthly fiscal-outlay sources (no vintaged archive is available locally).
Production's government bridge is unchanged.

## Early-quarter gap and production backup (2026-10-06)

The daily run warned "government missing forecast" from 2026-10-01: production
targets the calendar quarter, and the fiscal input for the previous quarter is
only released with its advance GDP. `python -m gdp.backtest.government_early_quarter`
replays item 25's candidates on the first four weekly dates of every quarter,
2016-Q1–2026-Q2 (168 dates, 42 quarters); the primary is missing on **all 168**.
Item 25's grid did not sample these dates.

| Government MAE, pp | AR | mean4 (bounded) | employment/AR | lagged fiscal | last released | zero |
|---|---:|---:|---:|---:|---:|---:|
| All (168) | **2.080** | 2.177 | 2.248 | 2.456 | 2.525 | 2.404 |
| Since 2023 | **2.212** | 2.532 | 2.292 | 2.234 | 2.615 | 2.955 |
| 2020 | 2.448 | 3.044 | 3.645 | 5.809 | 2.610 | 2.272 |

On user decision, production now uses the AR backup as the government release
fallback. It changes only dates where the fiscal input is unavailable; the
headline effect versus the previous implicit rescaling was not separately tested.

