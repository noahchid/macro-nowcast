# Probability calibration evidence — item 19

Evaluated locally September 16, 2026. No replacement probability policy is
promoted. Interval improvements must be assessed separately; improved coverage
alone cannot pass the probability gate. This work preserves all existing numeric
coverage and per-threshold Brier requirements.

## Inflation

The legacy gate now aligns baseline, headline calibration and core calibration
by target date, training cutoff and horizon. Every policy uses the same finite
cohort across interval bounds and all required probabilities. Duplicate keys,
conflicting forecasts/outcomes and invalid bounds are rejected or excluded;
excluded rows are counted and prevent a successful gate. Metrics are recomputed
from paired bounds and probabilities. The original 69-row sample loses no rows.

The diagnostic climatology previously admitted any target earlier than the
forecast target, including targets after the training cutoff at longer horizons.
It now uses same-horizon targets on or before the training cutoff. This repairs
its target-clock comparison, but does not manufacture historical release dates.
The numerical coverage and Brier requirements remain unchanged. The rerun exits
**1** as expected: coverage passes, Brier still fails at >3%, >3.5% and >4%.
No historical anecdote or zero-event exception can waive that verdict.

A separate six-policy screen tests same-horizon isotonic, raw Student-t blend,
empirical residual probabilities, historical event frequencies and a fixed
50/50 blend against archived bootstrap probabilities. None of the replacement
policies passes every threshold. The fixed blend repairs >3% but still loses at
>3.5% and >4%. Those higher thresholds have zero events in the 23-month evaluation
window, although they do occur in the full historical sample. Do not choose
near-zero probabilities merely to win that window.

See [inflation policy results](INFLATION_PROBABILITY_VALIDATION.md). Inputs are
legacy revised data and target-clock proxies, not current release-vintage
forecasts. Same-horizon isotonic also differs from the original gate's pooled
isotonic training. Both results are labeled separately and neither is a live
promotion certificate.

## Labor and GDP

[Labor results](LABOR_PROBABILITY_VALIDATION.md) reuse dated payroll/unemployment
cadence forecasts with strictly earlier released outcomes, unique monthly error
history, and matching release horizons. They compare interval candidates with
saved raw intervals and compare probabilities with prior event frequencies on
common finite dates. Filters expose weekday/current-target eligibility without
pretending the fixed grid contains actual emailed forecast receipts.

On 41 comparable 14-day forecasts since 2023, payroll's 24-period signed-error
90% band covers 95.1% versus 82.9% for saved raw bootstrap, with interval score
488.8K versus 520.9K. Its recent-period score worsens, however, and empirical
event frequencies beat its payroll probabilities at all three thresholds.
For unemployment, the new symmetric absolute-error rank band raises coverage
from the signed-error band's 78.0% to 82.9%, but widens it from 0.463 to 0.750
percentage points and worsens interval score from 0.860 to 1.016. Neither reaches
nominal 90% coverage in this cohort. No interval replacement is promoted.

[GDP compatibility audit](GDP_CALIBRATION_EVIDENCE.md) shows why its old PASS
cannot be reused for current model changes. It validates eight older quarters
without release timestamps or model signatures; saved vintage/cadence replays
also predate recent code changes. Rebuilding the same anonymous error store
would not repair that incompatibility. A new current-policy replay and dated
calibration receipts remain necessary under #21/#24/#26.

## Saved evidence and follow-through

- `results/backtest/probability_validation/inflation/`: candidate probabilities,
  paired Brier scores, events, horizons and input/code hashes.
- `results/backtest/probability_validation/inflation_gate/`: corrected legacy
  regression gate, common-cohort counts and expected failing verdict.
- `results/backtest/labor_probability_validation/`: interval/probability rows,
  common-cohort summaries, release-history audit and input/code hashes.

All comparisons are retrospective development evidence. No production models,
calibration stores, reported forecasts or deployed pipeline were changed.
Future work is retained in #28 for inflation first-release/current-model
validation and rare-event evidence, #29 for unemployment interval validation,
and #24/#27 for versioned calibration and prospective payroll comparisons.

Verification: **807 tests passed**, with 14 existing dependency deprecation
warnings. The isolated legacy inflation gate exits 1 on its expected three Brier
regressions. Research artifacts preserve code/input hashes; no daily pipeline,
email, network pull, deployment or model refit was run.
