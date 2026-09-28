# Inflation probability development validation

**Superseded for release-causal questions (2026-09-18):** this screen remains the
record of the six-policy legacy comparison, but it scores revised data under a
target-clock availability proxy. Item #28 rebuilt the same gate on archived
release vintages, first-release targets and strictly released error pairs; see
[release-causal probability validation](INFLATION_RELEASE_CAUSAL_PROBABILITY.md).
Its verdict is also "no promotion": the tail thresholds improve but 2.5–3.0 does
not, and 90% coverage fails.

This screen does **not** establish release-causal accuracy. It reuses the legacy revised-data `walkforward_results.csv`; `train_end` is a target-date availability proxy, not a verified publication timestamp. No production models, probability floors, calibration gate, intervals, or reported forecasts changed.

The six policies are the archived bootstrap baseline, current isotonic algorithm, raw Student-t/empirical blend, empirical residual probability, prior event frequency, and a fixed 50/50 baseline/isotonic blend. Every threshold uses identical finite rows across all six policies. Training uses only earlier target dates on or before `train_end`, separately for each horizon, with one row per target. Configured COVID exclusions remain unchanged. The empirical and event-frequency alternatives are unfloored diagnostics; production probability floors remain intact.

The shared `validate_calibration` and `expanding_raw_probs` implementations are called separately by horizon. Consequently, “current isotonic” here means the **current algorithm under same-horizon training**, whereas the existing production validation algorithm pools isotonic training pairs across horizons. This screen does not replace that gate or claim numerical identity with its probabilities.

The evaluated dates span March 2024–February 2026: 69 horizon rows across 23 distinct target months. Event counts below count distinct target months, not three repeated horizon observations.

| CPI YoY threshold | Event months | Archived Brier | Same-horizon isotonic Brier | 50/50 blend Brier | Isotonic Brier requirement |
|---|---:|---:|---:|---:|---|
| >2.00% | 23 | 0.048155 | 0.036453 | 0.038475 | Pass |
| >2.25% | 23 | 0.165669 | 0.088772 | 0.119373 | Pass |
| >2.50% | 17 | 0.301495 | 0.208803 | 0.244946 | Pass |
| >2.75% | 10 | 0.250184 | 0.205093 | 0.217090 | Pass |
| >3.00% | 4 | 0.153551 | 0.163678 | 0.149074 | **Fail** |
| >3.50% | 0 | 0.000244 | 0.024853 | 0.006981 | **Fail** |
| >4.00% | 0 | 0.000000009 | 0.003587 | 0.000897 | **Fail** |

Zero-event thresholds remain in the assessment. Their archived near-zero probabilities outperform positive calibrated probabilities during this window; that does not establish that zero probabilities are appropriate prospectively. The fixed blend improves the >3% result but still fails both higher thresholds. No gate requirement has been relaxed and no candidate is promoted. Per-horizon results and all six policy scores are retained in the artifacts.

Reproduce offline with `PYTHONPATH=src .venv/bin/python -m inflation.backtest.probability_validation`. Outputs are under `results/backtest/probability_validation/inflation/`: `predictions.csv`, `summary.csv`, and `report.json`. The report records input/source SHA-256 hashes, date counts, events, common-cohort sizes, and limitations. Tests check future-label invariance, shared finite cohorts, zero-event retention, duplicate targets, and invalid training clocks.

Independent first-release vintage probability validation and prospective monitoring are still required before promotion. This reused development sample is not an untouched holdout; the probability-only screen does not satisfy or replace the existing interval coverage gates.
