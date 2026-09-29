# Inflation joint bootstrap and recursive horizon uncertainty — item 40

## Where the bootstrap reaches production

Headline and core 90% bands and threshold probabilities come from the release-
masked OOS calibrators at horizons 1–3. The item-residual bootstrap is used for
(a) headline/core bands and probabilities whenever the calibrators do not apply —
horizon 4 or more (delayed CPI releases) or missing calibrators — (b) per-item
bands, and (c) the monthly forecaster's intervals. Item 28's release-causal panels
also report it as the pre-calibration baseline.

Current defects: each item draws its own residual indices, so co-movement across
items is discarded despite the comments; every forecast adds a single one-month
residual however many unpublished months it bridges; item bands use numpy's
unseeded global generator; items with fewer than ten residuals silently add no
uncertainty.

## Pre-registered comparison (written 2026-09-28, before any candidate was run)

Harness: item 28's release-causal replay (`release_causal_probability.py`) —
the `production_frozen` (2023-01→2026-08) and `causal_expanding` (2019-01→2026-08)
panels at the production 15th-of-month cadence, first-release targets, the same
fitted models and rows. Each candidate is computed from the models fitted at that
cadence date.

| Candidate | Residual sampling | Horizon |
|---|---|---|
| `independent` | Current: separate indices per item | One residual |
| `joint` | One common month per draw for all items | One residual |
| `independent_path` | Separate indices per item and step | Propagated through each item's own AR coefficients over its unpublished months |
| `joint_path` | One common month per draw and step | Propagated as above |

Joint sampling uses months where every eligible item has a residual. If that
common set has fewer than 36 months, the item with the shortest residual history
is dropped from the joint set and sampled on its own, repeated until the common
set reaches 36; dropped items are reported. Items with fewer than ten residuals
stay constant, as now, and are reported rather than hidden. Steps for an item are
the months from its last observed value in the as-of panel to the target (zero
steps means the value is observed and has no error). Exogenous predictors in
bridged months are treated as known (a stated limitation).

**Metrics** (headline and core, each panel, common finite rows): 90% and 80%
coverage, mean width, interval score; Brier at item 28's headline thresholds,
reported only where the window contains both events and nonevents.

**Replacement rule.** A candidate replaces `independent` in production code when,
for both headline and core, its 90% interval score is lower on `causal_expanding`
(the larger panel, 77 scored rows) and no more than 10% higher on
`production_frozen` (29 scored rows). If several pass, the one with the lowest
summed `causal_expanding` interval score is chosen. Brier is reported, not gated,
because the calibrated path owns probabilities at horizons 1–3. Samples are small
and panels overlap in 2023–26, so a pass is development evidence only.

The horizon-4+ policy (calibrators do not apply) cannot be validated here: the
panels contain no such rows. It is decided separately and stated explicitly.

## Results (run 2026-09-28)

`PYTHONPATH=src python -m inflation.backtest.joint_bootstrap_validation` (a few
minutes). Outputs: `results/backtest/inflation_joint_bootstrap/`. The baseline is
the replay's existing bootstrap columns, i.e. exactly the current code. Every
row with a certified first release is scored (42 and 90 rows; the bootstrap needs
no calibration warm-up, unlike item 28's 29/77 scored calibrator rows). A rerun
reproduced the interval table exactly.

**Decision: no candidate passes; the independent draws stay.**

90% intervals (coverage / mean width in pp / interval score):

| Panel | Series | Independent (current) | Joint | Independent + path | Joint + path |
|---|---|---|---|---|---|
| production_frozen | headline | 78.6% / 0.65 / 1.82 | 61.9% / 0.46 / 2.22 | 73.8% / 0.65 / 1.80 | 64.3% / 0.49 / 2.17 |
| production_frozen | core | 92.9% / 0.64 / 0.76 | 90.5% / 0.53 / 0.72 | 92.9% / 0.65 / 0.71 | 92.9% / 0.57 / 0.66 |
| causal_expanding | headline | 73.3% / 0.59 / 1.30 | 63.3% / 0.43 / 1.72 | 75.6% / 0.61 / 1.30 | 64.4% / 0.45 / 1.70 |
| causal_expanding | core | 77.8% / 0.56 / 1.27 | 74.4% / 0.44 / 1.43 | 80.0% / 0.58 / 1.27 | 75.6% / 0.45 / 1.42 |

`independent_path` misses the rule only on causal-expanding core (1.269 vs 1.268).
80% intervals show the same pattern. Headline Brier is mixed with no consistent
winner (thresholds with both events and nonevents: 7 expanding, 5 frozen).

**Why joint sampling narrows the band.** Item residuals from the same month
offset each other: in the August 2026 production fit (156 common months, all 17
items) `other_services` correlates −0.91 with `mv_insurance` and −0.69 with
`transport_services`, reflecting the overlapping default basket (item 37). The
weighted joint residual sd is 0.151 pp versus 0.192 pp if items were independent.
Joint sampling honours that, but in-sample residuals already understate
out-of-sample error, so every item-residual bootstrap under-covers headline (62–79%
at 90%). Independent draws were partly compensating by accident. Correcting only
the sampling makes the reported band less honest, not more.

**Horizon propagation was barely exercised:** 124 of 136 rows were one step from
the last release (10 two-step, 2 three-step), so these panels cannot establish
multi-month behaviour.

## What changed

- The sampler and replay are research code (`inflation/backtest/joint_bootstrap.py`,
  `joint_bootstrap_validation.py`); `release_causal_probability.run_panel` gained an
  optional `extra_draws` hook that leaves item 28 outputs unchanged.
- Comments claiming a correlated bootstrap now say the draws are independent and why.
- Item bands used numpy's unseeded global generator; they now use a per-item seed,
  so they are reproducible and do not shift the aggregate draws.

## Remaining

The fallback bootstrap under-covers wherever it is used. A released-error fallback
(as for claims, #32) or the #42 index-consistent basket are the routes to honest
fallback bands, not residual resampling.

## Horizon 4+ policy (decided by the user, 2026-09-28)

When a delayed CPI release pushes the release-relative horizon past 3, headline and
core bands and probabilities use the horizon-3 released-error calibrator
(`daily_update.apply_calibration`), not the item bootstrap. The signal records
`calibration_horizon: 3` next to the true `horizon`, and the report warns that the
bands are likely too narrow. This is the least over-confident available option,
not a validated one: item 28 found 77–79% coverage for the calibrated path at 90%.
Dry run on stale local data (horizon 4): headline band 3.37–5.31% (1.94 pp) where
the item bootstrap gave 0.58 pp. Withholding the band was the alternative considered.
