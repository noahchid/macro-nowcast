# Unemployment move and ΔUNRATE challengers

Item #47, evaluated locally on 2026-11-12 on branch `research/labor-unemployment-move`.
**Neither model passes. Both stay research code; nothing is wired into the daily
signal or email.** The retired labor repo reported "+8.7% multiclass Brier skill"
for the move model. Under macro-nowcast's release-causal standard the move model
is indistinguishable from an expanding down/flat/up climatology. The ΔUNRATE delta
model does not beat a no-change point forecast. Both beat the current production
unemployment forecast. That says more about production's level bias (#29) than
about the challengers.

## Question

Commit `6443f26` in the retired `~/projects/labor` repo added two models that were
never ported:

- a three-state model, P(published U-3 change is ≤−0.1 / 0.0 / ≥+0.1 pp);
- a ridge regression on ΔUNRATE whose level forecast is the released M−1 rate
  plus the predicted change.

Both use current-month initial and continuing claims (levels and month-on-month
changes) plus last month's U-3. The move model uses last month's change; the delta
model uses last month's level. Do they beat the current production unemployment
forecast and simple baselines on the dates the daily report actually emits
forecasts, using only data available on each date?

## Method

**Port.** `src/labor/models/unemployment_move_model.py` and
`unemployment_delta_model.py` keep the retired estimators: standardized
multinomial logit with C=0.5, and TimeSeriesSplit-CV ridge over α∈{0.01…100}.
Both need at least 60 training months and exclude COVID months March–June 2020
from fitting. Their inputs now come from the calendar-month builder in
`unemployment_change_features.py`, which follows the `labor-monthly-calendar-v1`
conventions in [predictor alignment](LABOR_PREDICTOR_ALIGNMENT.md). Carries are
zero, and month-on-month changes are never taken across a missing month. If M−1
U-3 is unreleased, the forecast is *unavailable* rather than silently becoming a
two-step forecast. The production `targets.yaml` is untouched: challenger
predictor lists live in the modules.

**Replay** (`python -m labor.backtest.unemployment_move --grid {weekday_emissions,release_horizons}`):

- *Data availability.* Every forecast uses ALFRED values whose realtime start
  and observation date are strictly before the forecast date (`asof_series`).
  Current-month claims use the production partial-month / last-week proxy rule
  (`cadence_replay.inference_monthly`). The production bridge and both
  challengers are refit at every cutoff with `fit_available`. Training starts
  in 2002, where the vintage caches start.
- *Grids.* The primary grid is **weekday emissions**: every weekday of target
  month M before M's release, which is exactly when the daily report forecasts
  the calendar-current month. The secondary grid is the existing 28/14/7/1-day
  **release-horizon** grid; its production-comparable subset is weekday rows
  whose forecast date falls in M.
- *Window.* Replay runs from 2016, so that the reconstructed production
  calibrator has warmed up. Scoring covers target months January 2019–August
  2026.
- *Outcome.* The **published change**: first-print U-3 for M minus M−1 *in the
  same release vintage*. That is the change BLS reports, and it matters when the
  December-reference release revises seasonally adjusted history.
- *Production comparator.* This is the current unemployment bridge. Its
  predictive level distribution maps to rounded moves around the M−1 anchor, so
  P(up) = P(level ≥ anchor+0.05). The live probability policy is reconstructed
  causally. A pooled OOS calibrator (t-blend plus tail floor) is built from
  released, ex-COVID, final production-comparable receipts once 30 exist. Before
  that, production uses the raw in-sample bootstrap; the raw bootstrap is also
  scored separately. The replayed production point reconciles with the saved
  item #13 `every_cutoff` forecasts: 360/362 identical, and two differ by under
  0.01 pp, probably because of the #33 cache refresh. Production does not
  publish move probabilities: these are implied by its band distribution.
- *Baselines.*
  - **Climatology**: expanding frequency of rounded changes in the as-of U-3
    history, ex-COVID.
  - **Markov lag-1**: expanding P(move | last month's move), with add-one
    smoothing.
  - **No change**: P(flat)=1 for probabilities, and the M−1 level for points.
- *Scores.* Multiclass Brier (0–2) and log score (natural log; probabilities
  floored at 0.001; floor hits are counted). RPS is also saved. All comparisons
  use identical rows where every method is available.
- *Uncertainty.* Rows are averaged within each target month first, so each month
  counts once. 95% intervals come from a circular moving-block bootstrap of the
  monthly differences (block 6, 5,000 replications). Repeated dates within a
  month are not independent trials.

**Decision rule (from the brief).** A clear pass needs:

- paired wins over climatology, the lag-1 baseline and production on both
  scores;
- results that hold in recent periods;
- an adequate n.

Only a clear pass is wired, and then only as a labelled shadow field.

## Results — probabilities

Weekday-emission grid, which is entirely production-comparable. Lower is
better. A difference is challenger minus baseline, so a negative value favours
the move model.

| Sample | Rows / months | Move Brier | vs climatology | vs Markov lag-1 | vs production |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019–Aug 2026 | 1,486 / 85 | 0.645 | +0.007 [−0.032, +0.043] | −0.003 [−0.048, +0.035] | −0.135 [−0.309, +0.027] |
| Ex-COVID | 1,469 / 84 | 0.639 | +0.002 [−0.032, +0.035] | −0.008 [−0.050, +0.028] | −0.145 [−0.327, +0.013] |
| Stress 2020–21 | 346 / 20 | 0.556 | +0.009 [−0.131, +0.140] | −0.041 [−0.199, +0.101] | **+0.197 [+0.041, +0.364]** |
| Since 2023 | 711 / 41 | 0.670 | +0.007 [−0.015, +0.033] | +0.004 [−0.017, +0.027] | **−0.336 [−0.600, −0.080]** |
| Recent 24 months | 381 / 22 | 0.656 | −0.001 [−0.028, +0.028] | 0.000 [−0.026, +0.027] | **−0.583 [−1.029, −0.155]** |

| Sample | Move log score | Climatology | Markov lag-1 | Production | Move − climatology |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019–Aug 2026 | 1.087 | 1.057 | 1.071 | 1.432 | +0.030 [−0.037, +0.103] |
| Since 2023 | 1.100 | 1.090 | 1.094 | 1.916 | +0.011 [−0.019, +0.043] |
| Recent 24 months | 1.083 | 1.084 | 1.083 | 2.523 | −0.002 [−0.040, +0.040] |

The no-change baseline scores Brier 1.553 overall, so every method beats it
easily. Its log score is infinite whenever U-3 moves, which happened in 1,143 of
1,486 rows. Three move-model rows hit the log floor, all in 2020.

The release-horizon grid agrees (production-comparable: 193 rows / 84 months).
Move Brier 0.628 against climatology 0.637, a difference of −0.010
[−0.049, +0.026]. Against Markov 0.647 the difference is −0.019; against
production 0.785 it is −0.157 [−0.333, −0.008]. Log score is 1.065 against
climatology 1.056. Since 2023 the move model trails climatology slightly on both
scores.

The delta model's implied probabilities come from its in-sample change
residuals, rounded to the 0.1 grid. They also do not beat climatology. Weekday
grid: Brier 0.623 vs 0.639, −0.015 [−0.062, +0.029]. Since 2023: +0.007
[−0.027, +0.037]. Recent 24: +0.012 [−0.038, +0.050]. Its log score is worse
than climatology in every sample.

**Reliability.** Across 1,486 weekday rows, observed frequencies are down 46.4%,
flat 23.1% and up 30.5%.

| Mean forecast probability (down/flat/up) | Down | Flat | Up |
| --- | ---: | ---: | ---: |
| Move model | 50.9% | 25.7% | 23.4% |
| Delta-implied | 49.2% | 22.8% | 28.0% |
| Climatology | 44.2% | 26.3% | 29.5% |
| Markov lag-1 | 43.3% | 26.8% | 30.0% |
| Production (reconstructed policy) | 35.1% | 12.9% | **52.0%** |

The move model's sharpness is mostly miscalibrated. Its 870 rows with P(up) in
0.2–0.3 were up 41.3% of the time. Its 640 rows with P(down) in 0.4–0.5 were
down only 33.1% of the time. There is some discrimination: one-vs-rest AUC is
0.62 (up) and 0.63 (down), against 0.64/0.64 for production and 0.64/0.67 for
the delta-implied probabilities. That ranking skill is too weak to beat the base
rates on proper scores. Argmax accuracy is 43.2% against climatology's 46.4%.

## Results — point forecasts (ΔUNRATE delta model)

Weekday grid, identical rows. MAE/RMSE are in percentage points and weight
months equally; bias is forecast minus first print. The bracket is delta-model
MAE minus no-change MAE.

| Sample | Rows / months | Delta MAE / RMSE | No change | Production bridge | Delta − no change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ex-COVID | 1,490 / 85 | 0.162 / 0.297 | 0.167 / 0.296 | 0.231 / 0.333 | −0.005 [−0.024, +0.013] |
| Since 2023 | 711 / 41 | 0.103 / 0.126 | 0.098 / 0.121 | 0.242 / 0.271 | +0.006 [−0.004, +0.017] |
| Recent 24 months | 399 / 23 | 0.084 / 0.099 | 0.078 / 0.093 | 0.309 / 0.325 | +0.005 [−0.006, +0.017] |

Including COVID, delta MAE is 0.344 against 0.326 for no change. The delta model
beats production by 0.14 pp since 2023 and 0.22 pp over the recent 24 months,
with intervals excluding zero. It does not beat last month's rate. Production
bias is +0.22 pp since 2023 and +0.31 pp in the recent 24 months. That bias is
also why production's implied P(up) sits at 85–98% in every recent month. The
release-causal pooled-OOS calibrator corrects only the average bias of its older
error bank. Production probabilities win only in the 2020–21 stress window, by
0.197 Brier [+0.041, +0.364].

## Why the retired +8.7% does not survive

Re-running the retired-style walk-forward with the ported model reproduces the
claim: **+8.8%** Brier skill over climatology, ex-COVID, 83 months. That run uses
today's revised `labor_monthly.csv`, full-month current claims and revised labels.
The same run gives −0.6% including COVID and +1.1% since 2023. Three things
inflate it:

1. The full-month claims average includes weeks after the forecast date. At month
   end it also includes weeks not yet released. Live forecasts see only a
   partial month or the last-week proxy.
2. Revised claims and U-3 replace what was known at the time.
3. The headline number was computed ex-COVID.

Even on the last weekday of each month, when partial-month claims are most
complete, the release-causal gain is only −0.011 Brier [−0.055, +0.030]
(85 months).

## Decision

**Fail. No shadow wiring.** The move model is not better than climatology or
the lag-1 Markov baseline on either score in any sample. Since 2023 its point
estimates are slightly worse. It beats production only because production is
biased, and it loses to production in the 2020–21 stress window. The delta model
loses to no change in recent periods. Both remain research code with tests. The
production unemployment bands and probabilities are unchanged.

This sharpens #29. The unemployment problem is not missing direction
information that claims could supply. The production level forecast is
persistently biased: it is worse than no change by 0.14 pp MAE since 2023, and
its implied move probabilities score far worse than base rates. A reasonable
next step under #29 is to test bias-corrected or no-change-anchored production
points and bands.

## Lookahead and data problems found

- **Retired evaluation:** it used full-month and revised data, as described
  above.
- **Inference misalignment in the retired move model.** It looked inputs up by
  position, so live inference used the U-3 change two months back, Δ(M−2), while
  training used last month's change, Δ(M−1). When current-month claims were
  missing, both retired models silently used the previous month's claims. The
  retired `label_move` mapped missing changes to "flat". All three are fixed and
  regression-tested.
- **December-reference releases.** These revise seasonally adjusted U-3 history.
  In 31 weekday rows (the December 2022 and December 2025 targets), the M−1
  anchor known on the forecast date differs from the same-vintage prior month
  used for the published change. Labels follow the published change.
- **Missing October 2025 U-3.** There is no October 2025 release, so the November
  2025 move is undefined and unscored. December 2025 has no lag-1 move, so the
  move model and Markov baseline are unavailable for it. 408 weekday rows fall
  before the M−1 release and are excluded as `anchor_unreleased`.
- **Cache cutoff.** The cached vintages end with the August 2026 print
  (realtime 2026-09-04). No FRED pull was made, so September/October 2026 prints
  are not included.

## Limits

- Repeated dates within a month are dependent. The effective sample is the month
  count (≈85 overall, 41 since 2023, 22 recent), which is small for detecting
  Brier differences of about 0.01.
- Date-only availability excludes same-day releases, which is conservative.
- Refitting at every cutoff is not the production refit cadence. Item #13 found
  cadence effects negligible for unemployment.
- Production move probabilities are a reconstruction of the live calibrator
  policy on replayed receipts, not archived emails.
- Challenger hyperparameters (C, α grid, features) were taken unchanged from the
  retired repo and not tuned here, so there was no selection on the evaluation
  sample.

## Reproduce and evidence

```sh
PYTHONPATH=src .venv/bin/python -m labor.backtest.unemployment_move --grid weekday_emissions   # ~25 min
PYTHONPATH=src .venv/bin/python -m labor.backtest.unemployment_move --grid release_horizons
PYTHONPATH=src .venv/bin/python -m pytest tests/labor/test_unemployment_move_model.py \
  tests/labor/test_unemployment_delta_model.py tests/labor/test_unemployment_move_eval.py -q
```

Row-level predictions are under `results/backtest/labor_unemployment_move/{grid}/`
(local, ignored). Committed evidence lives in
[`labor-validation/`](labor-validation/):

- `unemployment_move_{grid}_{cohort}_{paired,points,reliability}.csv`;
- per-grid manifests with input/code SHA256, status counts and class counts;
- `unemployment_move_revised_walkforward.json`, the retired-style diagnostic.

In the weekday grid every row is production-comparable, so only that cohort is
committed. The retired `model_health.py` and `health_check.py` were not ported.
Their baseline gates read revised walk-forward CSVs, and macro-nowcast already
covers health monitoring with `runner/health_check.py`,
`runner/operational_monitor.py`, `source_health.py` and the release-vintage
scorecards.
