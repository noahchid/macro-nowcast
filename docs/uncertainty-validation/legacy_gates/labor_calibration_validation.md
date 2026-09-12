# Phase 1 Calibration Validation — NFP

Evaluation: most recent 24 ex-COVID months (2024-06-01 .. 2026-05-01), expanding — every calibrated value at t was computed from out-of-sample walk-forward errors strictly before t.

Methods: `before_insample_bootstrap` = prior default (in-sample residual bootstrap, scale 1.0); `bandaid_scale2_bootstrap` = the ad-hoc residual_scale=2.0 multiplier; `calibrated_oos` = signed split-conformal intervals + t-blend threshold probabilities from out-of-sample errors (vol-conditioned; intervals require >= 30 OOS errors, probabilities >= 20 — guarded by the 1/(2n) tail floor; the expanding isotonic layer activates at >= 60 (prob, outcome) history pairs). Climatology Brier reported for honesty (not gated).

| metric | before_insample_bootstrap | bandaid_scale2_bootstrap | calibrated_oos | climatology |
|---|---|---|---|---|
| coverage_90 | 0.8750 | 0.9583 | 0.9583 | nan |
| coverage_80 | 0.5417 | 0.9167 | 0.8333 | nan |
| width_90 | 272.2790 | 543.3617 | 473.3915 | nan |
| width_80 | 192.7152 | 385.5443 | 313.2055 | nan |
| brier_gt_0 | 0.2147 | 0.2351 | 0.2113 | 0.2294 |
| brier_gt_50 | 0.2688 | 0.2633 | 0.2600 | 0.3725 |
| brier_gt_100 | 0.2475 | 0.2236 | 0.2342 | 0.4188 |
| brier_gt_150 | 0.1984 | 0.1890 | 0.1755 | 0.4229 |
| brier_gt_200 | 0.0752 | 0.0900 | 0.0739 | 0.3530 |

## Gate

- PASS — 90% coverage in [80,98]: 95.8%
- PASS — 80% coverage in [68,92]: 83.3%
- PASS — Brier gt_0 <= in-sample baseline: 0.2113 vs 0.2147
- PASS — Brier gt_50 <= in-sample baseline: 0.2600 vs 0.2688
- PASS — Brier gt_100 <= in-sample baseline: 0.2342 vs 0.2475
- PASS — Brier gt_150 <= in-sample baseline: 0.1755 vs 0.1984
- PASS — Brier gt_200 <= in-sample baseline: 0.0739 vs 0.0752

**Overall: PASS**