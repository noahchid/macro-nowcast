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
