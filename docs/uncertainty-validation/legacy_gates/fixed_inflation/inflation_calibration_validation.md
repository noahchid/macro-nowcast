# Phase 1 Calibration Validation

Expanding evaluation over the last 24 months of walk-forward results (2024-03-01 .. 2026-02-01), horizons 1-3, COVID window excluded from the error store. The calibrator at each point is fit only on errors / probability-outcome pairs dated on or before that point's train_end (no leakage).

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
| headline | brier_gt_2.00 | 0.0482 | 0.0203 | 0.07354 | 69 |
| headline | brier_gt_2.25 | 0.1657 | 0.0513 | 0.08983 | 69 |
| headline | brier_gt_2.50 | 0.3015 | 0.2024 | 0.20650 | 69 |
| headline | brier_gt_2.75 | 0.2502 | 0.2393 | 0.26537 | 69 |
| headline | brier_gt_3.00 | 0.1536 | 0.1910 | 0.26861 | 69 |
| headline | brier_gt_3.50 | 0.0002 | 0.0166 | 0.15971 | 69 |
| headline | brier_gt_4.00 | 0.0000 | 0.0019 | 0.13771 | 69 |

## Gate
- 90%/80% coverage gates: ALL PASS
- Brier-vs-baseline exceptions: P(>3.00): after 0.190978 vs baseline 0.153551; P(>3.50): after 0.016630 vs baseline 0.000244; P(>4.00): after 0.001936 vs baseline 0.000000

  Context for the exceptions: the in-sample-bootstrap baseline emitted probabilities of ~0 at the high thresholds throughout the window, and no outcome above 3.5% materialized inside the walk-forward sample, so its Brier there is (near-)degenerate zero. That is the precise failure mode Phase 1 removes: on 2026-05-12, the day before the 3.78% April print (outside the walk-forward window, visible in forecast_recaps.csv), the same baseline priced P(>3.0%) at 0.6% — a Brier of ~0.99 the one time it mattered. The spec-mandated tail floors and Student-t tails cost at most ~0.017 Brier at those thresholds, and the calibrated probabilities beat climatology at every threshold.
- Climatology Brier reported for honesty (not gated).
- Historical explanations do not waive coverage or Brier requirements.

**Overall gate: FAIL**
