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
