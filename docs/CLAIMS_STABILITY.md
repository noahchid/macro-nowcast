# Claims recursive stability and baseline promotion — item 32

## Pre-registered gate (written 2026-09-27, before any candidate was run)

Grid: the frozen item 11/22 release grid — 609 first-release target weeks,
cutoffs 28/14/7/1 days before release (2,436 forecasts), verified input hashes.
Every candidate refits at every cutoff on the same as-of snapshot.

**Development:** targets 2015–2022 (includes the 2020 shock).
**Holdout:** targets 2023 onward. Item 22 already reported 2023+ scores for the
production core, rolling fits and baselines, but no new candidate below has been
scored on it. Candidate definitions and guard constants are fixed here and are not
tuned after looking at holdout results.

Candidates (same core features as production: ICSA lags 1/2/4, prior 4-week mean,
CCSA lag 2; financial inputs excluded per item 22):

| Policy | Definition |
|---|---|
| `corrected_core` | Production: expanding OLS in levels, recursive (archived replay) |
| `last_known`, `last_four_week_mean` | Baselines (archived replay) |
| `guarded_core` | Production point if 0.5 ≤ forecast/last-known ≤ 2, else last-known |
| `stable_core` | Production point if the fitted effective AR(4) polynomial has all companion roots with modulus < 1, else last-known |
| `log_core` | Same OLS/features on log ICSA and log CCSA, recursive, exponentiated |
| `log_huber` | `log_core` estimated with a Huber robust M-estimator |
| `log_direct` | Log OLS fitted separately for each step count (y[t+s] on information at t); no recursion |

**Admissibility:** a forecast is admissible when it is finite, positive and at
most twice the highest claims value known at the cutoff. Inadmissible forecasts
stay in the scoring (never trimmed).

**Accuracy metrics:** MAE on a common finite cohort across all policies, by
horizon (28/14/7/1 days); RMSE and bias reported alongside.

**Stage 1 (development):** a policy passes when every development forecast is
admissible and its MAE is below `corrected_core` at all four horizons in each of:
2015–2022 overall, 2015–2022 excluding 2020, and 2020 alone.

**Stage 2 (holdout):** a stage-1 policy passes when every holdout forecast is
admissible, its MAE is below `corrected_core` at all four horizons, and it is no
more than 5% worse than the better of the two baselines at every horizon.

A stage-2 pass makes a policy eligible to replace the reported point, subject to
a separate interval/probability check (bands rebuilt from that policy's own
matching released errors). Baselines are held to the same gate. If no fitted
candidate passes but a baseline does, the baseline is the eligible replacement.
Multiple candidates are compared on the same data, so a pass is development
evidence, not proof of prospective skill.

## Results (run 2026-09-27)

Run `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m labor.backtest.claims_stability`
(about 25 minutes). Outputs: `results/backtest/claims_stability/`. Refitting the
production core at every cutoff reproduces the archived replay to 4e-9 claims, so
candidates and the archived production forecasts are on the same footing.

**Gate verdict:**

| Policy | Stage 1 (dev) | Stage 2 (holdout) | Why it fails |
|---|---|---|---|
| `log_huber` | pass | **pass** | — |
| `last_four_week_mean` | pass | **pass** | — |
| `last_known` | pass | fail | 14-day MAE 10.8% worse than the four-week mean |
| `log_core` | fail | — | 4 inadmissible 2020 forecasts (above twice the known maximum) |
| `log_direct` | fail | — | 1 inadmissible 2020 forecast |
| `guarded_core` | fail | — | Identical to production outside 2020: the guard never fires |
| `stable_core` | fail | — | Identical to production outside 2020; 20 explosive core fits, all in 2020 |

MAE in thousands of claims (common finite cohort, 28 / 14 / 7 / 1 days before release):

| Policy | 2015–22 ex-2020 | 2020 | Holdout 2023+ |
|---|---|---|---|
| Production core | 30.1 / 26.0 / 24.2 / 18.6 | 12,991 / 3,661 / 1,989 / 649 | 56.4 / 37.3 / 28.4 / 19.5 |
| Last known | 22.6 / 20.4 / 18.1 / 13.9 | 948 / 671 / 497 / 261 | 13.6 / 13.0 / 12.0 / 9.5 |
| Four-week mean | 24.6 / 20.2 / 18.2 / 16.0 | 1,041 / 810 / 668 / 518 | 13.1 / 11.7 / 11.2 / 9.9 |
| **`log_huber`** | **20.6 / 17.6 / 15.9 / 12.8** | 745 / 585 / 481 / 326 | **12.6 / 12.2 / 11.6 / 9.3** |

Holdout bias at 28 days: production +56.4K, `log_huber` +5.0K, four-week mean +1.8K,
last known −0.7K. Every `log_huber` fit is stable (largest companion root 0.935).

**Why production is biased in normal times.** The guard and root-stability variants
never change a non-2020 forecast, so production's recent error is not recursive
explosion. It is level OLS whose coefficients are dominated by the 2020 weeks
(claims in the millions); the fitted dynamics then pull recent forecasts upward.
Log scale plus a robust M-estimator removes that leverage without discarding data.

**Caveats.** In 2020 `log_huber` is the best policy at 28 days but worse than last
known at 1 day (326K vs 261K MAE). Seven policies were compared on the same data;
two passed. The screen refits at every cutoff rather than on the Thursday cadence.

### Intervals (matching released errors, ≤52 prior same-horizon, 90%)

Holdout, log-scale bands (positive by construction; level bands give nearly
identical holdout results but negative lower bounds for production in development):

| Policy | 1 day: coverage / width / score | 28 days: coverage / width / score |
|---|---|---|
| Production core | 87.3% / 71.1K / 99.6K | 90.3% / 61.9K / 77.4K |
| Four-week mean | 90.5% / 40.8K / 51.9K | 89.7% / 57.9K / 72.1K |
| `log_huber` | 88.4% / 39.3K / 52.8K | 89.2% / 50.7K / 62.8K |

2020 coverage is 67–86% for every policy and band method: empirical bands do not survive a regime
break.

### Threshold probabilities (P > 250K, Brier; lower is better)

| Window (events) | Production | Four-week | Last known | `log_huber` | Climatology |
|---|---|---|---|---|---|
| 2015–22 ex-2020, 1 day (138) | 0.069 | 0.067 | 0.062 | **0.056** | 0.130 |
| 2015–22 ex-2020, 28 days (134) | 0.101 | 0.091 | 0.103 | **0.085** | 0.149 |
| Holdout, 1 day (6) | 0.105 | 0.039 | 0.042 | 0.040 | **0.030** |
| Holdout, 28 days (6) | 0.049 | 0.044 | 0.053 | 0.037 | **0.032** |

`log_huber` probabilities beat production everywhere and beat climatology when
events are common, but not in the six-event holdout. 300K/350K had no holdout
events and cannot be assessed.

## Promotion (2026-09-27, approved by the user)

**Point.** `targets.yaml` sets `model_scale: log`, `estimator: huber` for claims;
ClaimsModel estimates the same features with `HuberT` on log ICSA/CCSA under
feature version `claims_log_huber_v1`. Saved level fits fail the version gate and
`ensure_current_claims` refits them on the next daily run. Level/OLS remains
available by config, and the item 11/22/32 research harnesses are pinned to it.

Production builds lag features from the full history before applying the 2010
training start; the screen trimmed first, dropping a few warm-up weeks. On every
1- and 7-day grid date the production point differs from the screened one by a
median 0.01–0.04% per year (maximum 1.2%, in 2020); holdout MAE is 9,261 vs 9,267
(1 day) and 11,570 vs 11,582 (7 days). The gate result is unaffected.

**Intervals.** `python -m labor.backtest.claims_promotion` fits the exact production
model at every 1- and 7-day cutoff. Its in-sample log-residual bootstrap is too
narrow, so it is **not** used:

| Holdout 2023+ | 1 day: coverage / width | 7 days: coverage / width |
|---|---|---|
| In-sample log bootstrap | 82.5% / 31.3K | 73.4% / 31.4K |
| Matching released errors | 88.4% / 39.3K | 89.9% / 48.6K |

Production bands therefore use matching released errors (`labor/claims_errors.py`):
the last 52 log errors released before the forecast day, minimum 26, in the
1-day bucket (forecasts 1–3 days before release) or the 7-day bucket (6–7 days).
The seed (`src/labor/config/claims_error_seed.csv`, 1,213 rows) holds the exact
production spec's replay errors against first releases, with actual release dates.
New errors come from archived `observed_run` forecasts of the current version made
exactly 1 or 7 days before the nominal Thursday release, paired with first prints
recorded by live daily runs (`data/processed/claims_first_release.csv`). Holiday
weeks release a day early, so the nominal date only makes the cutoff conservative.
Forecasts outside both buckets (release gaps) fall back to the bootstrap and say so.

**Probabilities** use the same errors: P(claims > t) is the share of matching
errors that would carry the point above t. Laplace (k+1)/(n+2) and conformal
(k+1)/(n+1) adjustments were compared on the seed using 2015–22 ex-2020 Brier
only; the raw share was best at every threshold and horizon, so it is kept. A
raw zero was followed by an event 3 times in 1,162 development cases, 0 in 872
holdout cases and 5 in 49 during 2020.

**Dry run** (isolated copy, labor refit on cached data, run dated 2026-09-03):
week of 2026-09-05, production 217,874 [171,646, 255,377] with P(>250K) 6.7%
versus promoted 208,727 [182,518, 229,414], P(>250K) 0%, last print 210,000.

**Remaining.** Observed errors accumulate from deployment; the window is replay-only
until 26+ weeks of them exist in a bucket, and each observed week displaces the
oldest replay error. Validate observed coverage and Brier under #34. 2020-style
shocks remain uncovered by every policy.
