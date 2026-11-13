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

*(filled in after scoring)*
