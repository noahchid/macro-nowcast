# Phase 1 Calibration Validation

Expanding evaluation over the last 24 months of walk-forward results (2024-03-01 .. 2026-02-01), horizons 1-3, COVID window excluded from the error store. The calibrator at each point is fit only on errors / probability-outcome pairs dated on or before that point's train_end under the legacy target-clock proxy. Historical release timestamps are unavailable.

Common finite cohort: {'requested_rows': 69, 'paired_rows': 69, 'excluded_rows': 0}. Legacy target-clock/revised-data evidence; not a current-model release-vintage promotion gate.

Before = in-sample-residual bootstrap (the system this replaces). After = split-conformal intervals + t-blend/isotonic probabilities from out-of-sample errors.

| series | metric | before | after | climatology | n |
|---|---|---|---|---|---|
| headline | coverage_90 | 0.6377 | 0.9710 |  | 69 |
| headline | width_90 | 0.8347 | 1.8343 |  | 69 |
| headline | coverage_80 | — | 0.8406 |  | 69 |
| headline | width_80 | — | 1.2516 |  | 69 |
| headline | coverage_90_h1 | 0.8696 | 0.9130 |  | 23 |
| headline | coverage_90_h2 | 0.5652 | 1.0000 |  | 23 |
| headline | coverage_90_h3 | 0.4783 | 1.0000 |  | 23 |
| core | coverage_90 | 0.5072 | 0.9275 |  | 69 |
| core | width_90 | 0.5638 | 1.2057 |  | 69 |
| core | coverage_80 | — | 0.8551 |  | 69 |
| core | width_80 | — | 0.9351 |  | 69 |
| core | coverage_90_h1 | 0.7826 | 0.9130 |  | 23 |
| core | coverage_90_h2 | 0.4348 | 0.8696 |  | 23 |
| core | coverage_90_h3 | 0.3043 | 1.0000 |  | 23 |
| headline | brier_gt_2.00 | 0.0482 | 0.0203 | 0.07561 | 69 |
| headline | brier_gt_2.25 | 0.1657 | 0.0513 | 0.09237 | 69 |
| headline | brier_gt_2.50 | 0.3015 | 0.2024 | 0.20834 | 69 |
| headline | brier_gt_2.75 | 0.2502 | 0.2393 | 0.26913 | 69 |
| headline | brier_gt_3.00 | 0.1536 | 0.1910 | 0.27459 | 69 |
| headline | brier_gt_3.50 | 0.0002 | 0.0166 | 0.16457 | 69 |
| headline | brier_gt_4.00 | 0.0000 | 0.0019 | 0.14190 | 69 |

## Gate
- 90%/80% coverage gates: ALL PASS
- Brier-vs-baseline exceptions: P(>3.00): after 0.190978 vs baseline 0.153551; P(>3.50): after 0.016630 vs baseline 0.000244; P(>4.00): after 0.001936 vs baseline 0.000000

  Threshold regressions remain failures. Sparse or zero-event evaluation windows cannot establish tail reliability. The legacy baseline and calibrated policy must be assessed on additional untouched, dated release evidence before promotion.
- Climatology Brier reported for honesty (not gated).
- Historical explanations do not waive coverage or Brier requirements.

**Overall gate: FAIL**
