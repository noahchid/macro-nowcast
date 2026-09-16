# Payroll baselines and blends — item 18

Evaluated locally on September 16, 2026. Keep the reported payroll forecast
unchanged. Recent improvements do not support unconditional blend promotion,
and the causal adaptive gate's overall gain is small and uncertain.

## Comparison contract

Reuse the item 13 cadence replay without fitting models or retrieving data.
`python -m labor.backtest.payroll_blend_report` (with `PYTHONPATH=src`) produces
`results/backtest/payroll_baselines_blends/{predictions.csv,summary.csv,report.json}`.
The report hashes its source predictions, manifest, code and the exact PAYEMS
snapshot retained by that replay, verifying the snapshot against its manifest.
These results compare cadence and every-cutoff **ensemble policies**, not the
separate OLS/ridge children in the older ensemble-learning experiment.

There are 368 target/date pairs, January 2019–August 2026, at 28/14/7/1 days
before initial archived release. The common finite panel has 366 pairs over
92 target months; both model policies lack features on two dates. All six
baselines cover 368 dates. All metrics use the same finite rows across policies.
The current-target production-eligible subset contains 259 dates over 89 months;
other fixed-horizon dates do not represent the daily pipeline's actual target.

Payroll level vintages must be released strictly before the forecast date, and
reference months precede the target. Calendar-adjacent differences preserve gaps
and explicit missing release events. Baselines support only one/two-month steps
from the latest reference. Policies are last change, three-change mean/median,
six-change mean, six-level linear slope, and a damped trend (recent three-change
mean plus half its difference from the preceding three-change mean).
Fixed blends give the three-change mean 25% or 50% weight.

## Results

MAE in **thousands of jobs**; lower is better. Full RMSE, bias, horizon breakdown,
coverage and month-balanced paired gain intervals are retained in the artifacts.

| Policy | All dates | Since 2023 |
|---|---:|---:|
| Cadence ensemble | 494.80 | 96.25 |
| Every-cutoff ensemble | 495.08 | 96.29 |
| Last change | 694.51 | 98.34 |
| Three-change mean | 694.28 | 82.02 |
| Three-change median | 509.13 | 80.99 |
| Six-change mean | 667.03 | 77.25 |
| Six-level slope | 679.18 | 76.13 |
| Damped trend | 934.06 | 93.64 |
| Cadence + 25% mean | 522.94 | 88.03 |
| Cadence + 50% mean | 568.39 | 82.22 |
| Causal gated 25% mean | 492.65 | 90.76 |

The 25% cadence blend improves 2019 MAE from 70.93 to 67.75 and recovery
(2021–2022) MAE from 217.12 to 206.50. It worsens the 2020 shock from 2918.76
to 3187.56. Its recent MAE improves at each horizon: 96.66→86.75 (28 days),
94.80→87.48 (14), 95.06→87.58 (7), and 98.50→90.26 (1).
Production-eligible MAE worsens from 486.58 to 505.07.

The adaptive candidate chooses unchanged cadence or the 25% blend using the
latest 24 distinct prior target months with finite, already-released errors at
the same horizon. It requires at least 5% historical MAE improvement and no MSE
increase. Same-day releases cannot enter; current/future labels cannot decide
current weights. It selects the blend on 143 of 368 grid dates.
Its full-sample month-balanced MAE gain is 2.19K (95% interval −0.01 to 4.59K).
Production-eligible MAE is 484.66 versus 486.58; recovery slightly worsens to
218.90. This is insufficient evidence to activate adaptive weights.

Intervals here bootstrap 1,000 samples of target-month average paired gains,
not repeated horizon rows. They do not account for all serial dependence or
multiple candidate selection. This is a reused development grid with simulated
refits, not an untouched holdout or observed forecast receipts. Initial-release
labels inherit the replay archive's availability limitations, without an
independent BLS publication audit. No interval/probability policy is transferred
to a blended point forecast.

## Prospective follow-through

The local daily pipeline now attaches baseline points and fixed 25%/50% blends
to payroll archive runtime metadata. It preserves the reported point, intervals
and probabilities. Source levels receive a digest and the enclosing archive
retains its source snapshot. Observed versus restated eligibility comes from the
enclosing receipt; a backdated cache capture is not a historical vintage.
Optional capture failures produce an unavailable status without blocking primary
signals. No deployment or daily run was performed for this item, so this change
has not created actual paired observed receipts yet.

Combined-cache trailing NaNs are retained conservatively: padding from another
source cannot be distinguished from an explicit missing PAYEMS observation.
This can suppress otherwise valid two-month-step shadows. Source-specific
reference/retrieval provenance must precede any attempt to trim those rows.
Item 27 tracks that repair, collection and outcome pairing, holdout/cadence
validation and separate blend uncertainty calibration before promotion.
