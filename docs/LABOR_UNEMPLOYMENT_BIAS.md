# Unemployment forecast bias

Item #50 (follow-through on #29), 2026-11-12, branch `fix/unemployment-bias`.

## Question

Item #47's release-causal replay showed the production unemployment bridge
running above the first print by +0.22 pp since 2023 and +0.31 pp over the recent
24 months. Its implied probability of a rise sat at 85–98% every month. Why, and
what replacement should reach the daily signal and email?

## Root cause (established before candidates were scored)

The bridge is a **levels** regression:

    u_t = a + b·u_{t−1} + Σ c_i·x_{i,t}

The x_i are level predictors: claims monthly averages, JOLTS layoffs and quits,
manufacturing and temporary-help employment, and consumer sentiment. Because
OLS passes through the training means, the forecast step decomposes exactly as

    û_t − u_{t−1} = (1 − b)·(ū − u_{t−1}) + Σ c_i·(x_{i,t} − x̄_i).

With b below 1 the first term pulls every forecast toward the 2002-to-date
sample mean, ū ≈ 5.7%. Up to 2019 that pull was offset by the level predictors:
claims were low, temp help and quits were high, and sentiment was strong.
Since 2022 several of those levels have broken from unemployment:

- sentiment collapsed with inflation while unemployment stayed near 4%;
- temp-help employment has declined secularly;
- quits normalised.

The pull is no longer offset. At the cutoffs below, the decomposition of the
production fit (release-causal snapshot, same code as production) is:

| Cutoff | b | Mean-reversion term | Sentiment | Temp help | Claims (ICSA + CCSA) | Other | Forecast − last print |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019-11-20 | 0.851 | +0.37 | −0.04 | −0.18 | −0.07 | −0.07 | +0.01 |
| 2024-06-20 | 0.760 | +0.45 | +0.08 | −0.09 | +0.03 | −0.25 | +0.21 |
| 2026-08-20 | 0.880 | +0.19 | +0.06 | +0.03 | +0.00 | −0.03 | +0.26 |

(Columns use the training-mean-centred contributions; rows add up to the last
column within rounding.)

Excluding COVID months raises b (0.95 in 2026) and roughly halves the gap
(+0.14 pp), but does not remove it. The 2020 points are leverage that worsens
the problem, not the cause. Production bias by target year, on the weekday
emission grid:

| Year | 2016 | 2017 | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bias, pp | −0.03 | −0.01 | −0.06 | −0.01 | −0.15 | −0.07 | +0.09 | +0.22 | +0.31 | +0.33 |

Other explanations were checked and are not the cause:

- *Feature alignment.* Item #2 calendar features are used on both sides, and
  the replay forecasts match production code exactly.
- *Training window.* Expanding training is not the cause: the gap is present
  with and without COVID, and the mean-reversion target ū is a property of any
  long window.
- *Calibrator.* The calibrator is downstream; it shifts by the bank's mean
  error and so lags the drift.

The root-cause remedy is to remove the stationary-levels assumption. The
specification should be in month-on-month changes, imposing b = 1, so that no
sample mean is targeted and drifting level predictors cannot accumulate into
a level offset.

## Pre-registered candidates and gate

Written and committed before any candidate below was scored. Disclosure:
item #47 already reported no-change MAE (0.098 since 2023) and a claims-only
change model (0.103), so the no-change floor is not blind.

Candidates; every one is evaluated on identical rows:

- **P — production.** The current levels bridge.
- **A — differenced bridge (root-cause fix).** Same production predictors and
  lags, with the same bounded carries applied to *levels*, then converted to
  calendar month-on-month changes. A carried month therefore implies zero
  change. Target Δu; own lag Δu_{t−1}; OLS with HAC. March–June 2020 are
  excluded from fitting. Level forecast = latest released level (the existing
  one-month carry of u_{t−1}) + Δ̂.
- **B — rolling bias correction.** P minus the mean signed error (forecast −
  first print) of P's last 12 released, ex-COVID final receipts. With fewer
  than 6, no correction.
- **C — causal shrinkage.** L + w·(P − L), where L is the latest released level
  on the forecast date. w is the least-squares slope through the origin of
  (actual − L) on (P − L), over P's last 36 released, ex-COVID final receipts,
  clipped to [0, 1]. With fewer than 12 receipts, w = 1.
- **D — no change.** L.

Uncertainty for every candidate uses the live policy, rebuilt on that
candidate's **own** errors. A pooled `OOSCalibrator` is built from its released
(strictly before the forecast date), ex-COVID, production-comparable final
receipts, one per target month, once 30 exist; vol conditioning uses default
rules. It produces the 90%/80% intervals and P(>4.0/4.5/5.0) via the t-blend
with its tail floor.

Grid and window:

- *Grid.* Every weekday of target month M before M's first print, which is the
  daily report's emission grid. That includes days before M−1 is released.
- *Information.* Release-causal ALFRED snapshots (`asof_series`) with the
  production claims proxies. Models are refit at each cutoff.
- *Window.* Replay starts 2016-01 for calibrator warm-up. Scoring covers target
  months 2019-01 to 2026-08.

Uncertainty: month-balanced means; 95% circular block bootstrap over months
(block 6, 5,000 reps) for paired differences X − P.

**Gate.** X passes only if all of the following hold.

- **G1 point.** MAE difference vs P has a 95% upper bound below 0 both since
  2023 and in the recent 24 months, and |bias| since 2023 is at most 0.10 pp.
- **G2 stress.** 2020–21 MAE difference vs P is at most +0.05 pp (point), and
  the 2019+ ex-COVID MAE difference is at most 0.
- **G3 intervals.**
  - The 90% interval-score difference vs P has a 95% upper bound below 0 since
    2023 and in the recent 24 months.
  - Since-2023 90% coverage is not below P's.
  - The 2020–21 interval score is at most 1.10 × P's.
- **G4 probabilities.**
  - Threshold Brier, averaged over the three thresholds, has a 95% upper bound
    below 0 vs P since 2023 and in the recent 24 months.
  - The threshold-averaged log score since 2023 (floor 0.001) is below P's.
  - The 2020–21 Brier difference is at most +0.02.

  Per-threshold results are reported with event counts. Outside 2020–21,
  >4.5 has one event and >5.0 none, so those tails are reported but cannot
  establish reliability (#29).
- **G5 floor.** Since-2023 MAE is at most no-change MAE + 0.01 pp.

Selection among passing candidates is in this order:

1. Prefer A if it passes and its since-2023 MAE is within 0.01 pp of the best
   passing candidate.
2. Otherwise take the lowest since-2023 MAE.
3. If no candidate passes, production is left unchanged.

## Results

`python -m labor.backtest.unemployment_bias`. 1,951 scored rows / 91 months
have every method available (26 late-2025 rows have no bridge forecast). The
run was repeated three times during code refactors, with identical results.
Month-balanced means; the bracket is the difference vs production with a 95%
block-bootstrap interval. Brier and log scores are averaged over the three
thresholds.

| Metric | Sample | P production | A differenced | B bias-corrected | **C shrinkage** | D no change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MAE, pp | Since 2023 (43 mo, 907 rows) | 0.251 | 0.113 | 0.128 | **0.119** [−0.194, −0.071] | 0.109 |
| | Recent 24 (24 mo, 494 rows) | 0.329 | 0.088 | 0.124 | **0.119** [−0.243, −0.179] | 0.089 |
| | Stress 2020–21 (24 mo, 523 rows) | 1.225 | 1.070 | 1.234 | **1.111** [−0.337, +0.058] | 1.110 |
| | Ex-COVID 2019+ (87 mo) | 0.234 | 0.163 | 0.171 | **0.159** | 0.190 |
| RMSE, pp | Since 2023 | 0.287 | 0.136 | 0.155 | **0.143** | 0.135 |
| Bias, pp | Since 2023 | +0.228 | −0.028 | +0.058 | **+0.057** | −0.011 |
| | Recent 24 | +0.329 | +0.003 | +0.059 | **+0.079** | +0.014 |
| 90% coverage | Since 2023 | 50.3% | 89.7% | 90.4% | **87.6%** | 91.6% |
| | Recent 24 | 25.1% | 92.2% | 86.3% | **84.0%** | 94.5% |
| | Stress 2020–21 | 53.7% | 47.5% | 47.1% | **52.7%** | 57.7% |
| 90% width, pp | Since 2023 | 0.536 | 0.504 | 0.507 | **0.442** | 0.609 |
| 90% interval score | Since 2023 | 1.746 | 0.569 | 0.563 | **0.587** [−1.639, −0.703] | 0.746 |
| | Recent 24 | 2.413 | 0.526 | 0.547 | **0.612** [−2.150, −1.473] | 0.620 |
| | Stress 2020–21 | 21.69 | 18.58 | 21.79 | **19.53** | 17.94 |
| Threshold Brier | Since 2023 | 0.104 | 0.027 | 0.032 | **0.030** [−0.108, −0.045] | 0.035 |
| | Recent 24 | 0.141 | 0.039 | 0.043 | **0.039** [−0.142, −0.073] | 0.052 |
| | Stress 2020–21 | 0.028 | 0.058 | 0.036 | **0.031** [−0.006, +0.015] | 0.073 |
| Threshold log score | Since 2023 | 0.330 | 0.097 | 0.119 | **0.112** | 0.117 |
| **Gate** | | — | fail (G4 stress) | fail (G5) | **pass** | fail (G4 stress) |

Per threshold, since 2023, production → C:

| Threshold | Brier | Log score | Months above |
| --- | ---: | ---: | ---: |
| >4.0% | 0.096 → 0.048 | 0.309 → 0.190 | 25 |
| >4.5% | 0.208 → 0.041 | 0.642 → 0.139 | 1 |
| >5.0% | 0.007 → 0.000 | 0.038 → 0.006 | 0 |

Only >4.0% has enough events to say anything. The >4.5% and >5.0% gains mostly
come from no longer putting high probability on events that did not happen;
with one and zero events they say nothing about tail reliability (#29).
In 2020–21, C's per-threshold Brier is 0.059 / 0.010 / 0.026 against production's
0.048 / 0.017 / 0.019.

Why the other candidates failed:

- **A, the root-cause fix, fails one check.** Its 2020–21 threshold Brier is
  0.058 against production's 0.028, a difference of +0.030 [−0.001, +0.071],
  above the +0.02 limit. Most of the loss is at >5.0% (0.059 vs 0.019). Its
  bands, built from small pre-2020 change errors, were too narrow for the
  shock.

  A has the best recent point accuracy (0.088 MAE, +0.003 bias). Under the
  pre-registered rule it cannot be selected. It remains the strongest research
  candidate for a stress-aware uncertainty layer.
- **D fails the same check,** at +0.045 Brier.
- **B fails the no-change floor,** 0.128 vs 0.109 + 0.01. It also leaves a
  +0.06 pp bias.

## Decision

**C is promoted to production**, as `unemployment_shrink_to_last_released_v1`.
The emitted point, 90% band and threshold probabilities in
`signals/labor_unemployment.json` and the email now all come from the adjusted
forecast:

- **Point.** L + w·(bridge − L). L is the latest released rate, and w is
  re-derived and verified from the 36 stored receipts; it is currently
  **0.060**, using receipts through August 2026. The bridge has lost so much
  accuracy that w has fallen from about 0.5 (2020–2024) to 0.06, so the
  emitted point is now close to no change.
- **Band and probabilities.** The pooled OOS calibrator is built on C's own
  123 released, ex-COVID final-receipt errors (2016–Aug 2026). They are stored
  in `src/labor/config/unemployment_adjusted_errors.csv`, hash-bound to
  `unemployment_adjustment.yaml`. The old store held the biased bridge's
  revised-data walk-forward errors and is no longer read for unemployment.

  The store lives under `src/` because CI restores `data/processed` from its
  cache after checkout. A committed store there would be silently overwritten
  by the cached bridge errors and then re-committed.
- **Failure handling.** If the store hash does not match the state, the daily
  run drops the calibrator. It falls back to the adjusted bootstrap and raises
  a data notice. A notice also fires when the newest receipt is more than 120
  days old.
- **Audit trail.** The signal's `input_alignment.unemployment_adjustment`
  records the raw bridge forecast, L and its month, w and the state and store
  hashes. The archive snapshots include the state file and store.
- **Walk-forward.** `walk_forward.py` no longer overwrites the unemployment
  store.

The levels bridge is unchanged and still fitted; C needs it. The email layout
is unchanged.

## Before and after

**Live line for November 2026.** Same inputs as CI's 2026-11-11 signal: bridge
4.29%, latest released October print 4.1%.

| | Point | 90% band | P(>4.0) | P(>4.5) | P(>5.0) |
| --- | ---: | --- | ---: | ---: | ---: |
| Before (emitted) | 4.29% | 3.88 – 4.46 | 79% | 4.6% | 0.6% |
| After | 4.11% | 3.89 – 4.31 | 76% | 1.4% | 0.4% |

The email summary line changes from `Unemployment: 4.3% [3.9% .. 4.5%]` to
`Unemployment: 4.1% [3.9% .. 4.3%]`.

**Offline daily-run smoke test.** `python src/runner/daily.py --no-fetch --date
2026-06-15`, run after `refit.py --no-refresh --systems labor`. The local cache
ends with the May 2026 print, so this is the latest coherent run date. The June
first print was 4.2%.

| | Point | 90% band | P(>4.0 / >4.5 / >5.0) |
| --- | ---: | --- | --- |
| Before | 4.73% | 4.31 – 4.89 (misses 4.2) | 99% / 69% / 3% |
| After | 4.33% | 4.11 – 4.53 (covers 4.2) | 98% / 8% / 0.4% |

The smoke test uses the August 2026 state on a June date. It checks the
mechanics; it is not a causal score. The causal comparison is the gate table.

## Limits and follow-up

- **C undercorrects.** It still runs +0.06 pp high since 2023 and +0.08 pp in
  the recent 24 months, because w adapts over 36 months. Its 80% band covers
  only 72% since 2023, and its 90% band covers 88%, so it is still somewhat
  narrow. Both are large improvements on production (50% / 42%), not a
  calibration guarantee.
- **The state is refreshed monthly, not live.** The committed state first
  reflected receipts through the August 2026 print. `refit.yml` (the 15th) now
  runs `python -m labor.backtest.unemployment_bias --refresh-production`: it
  re-fetches the 11 replay series' ALFRED histories into an isolated stage
  (`data/processed/unemployment_bias_vintages/`, never the Fed monitor's
  `fed_vintages`), keeps the existing copy of any series whose pull fails or
  would lose or change a first print, reruns this gate through today, and
  rewrites the state and error store only if the gate still selects C. If it
  selects anything else the step fails visibly and the state is left for
  review. The daily email shows a stale-state notice once the newest receipt
  is >120 days old. Live calibration from observed receipts is #34.
- **This is a cross-section of a replay, not a prospective test.** The gate was
  pre-registered, but the no-change floor was not blind (see the disclosure
  above). Repeated weekdays within a month are dependent; uncertainty is per
  month.
- **Stress probability reliability remains unproven** for every candidate. The
  >4.5%/>5.0% tails are evidenced only by 2020–21.
- **Candidate A** should be revisited with stress-robust uncertainty, for
  example error banks that keep shock-period errors or a vol layer, before any
  swap.

## Verification and reproduction

- 1,087 tests pass. New tests cover:
  - the differenced bridge: carry and anchor semantics, the COVID mask, the
    no-change fallback and the schema guard;
  - the adjustment math, receipt causality, state round-trip and
    tamper/hash checks;
  - the store living outside the CI cache;
  - engine consistency of point, band and probabilities.
- The labor calibration gate passes. It covers NFP only and is unchanged.
- Evidence: `labor-validation/unemployment_bias_{summary,paired}.csv`, plus the
  manifest with input and code SHA256 values and the gate result.

```sh
PYTHONPATH=src .venv/bin/python -m labor.backtest.unemployment_bias                            # ~10 min
PYTHONPATH=src .venv/bin/python -m labor.backtest.unemployment_bias --write-production-state   # state + store
```
