# Integrated GDP alignment/policy comparison

370 matched dates; 9 same-day/post-release dates excluded from metrics. Conditional intervals recomputed identically under current release-causal policy.

| Window | Dates / quarters | Headline MAE baseline → integrated | Bootstrap coverage baseline → integrated | Conditional coverage baseline → integrated |
| --- | ---: | ---: | ---: | ---: |
| all_prerelease | 361 / 42 | 2.455 → 2.441 | 87.5% → 89.8% | 87.3% → 80.9% |
| ex_covid | 335 / 39 | 1.497 → 1.509 | 91.6% → 94.0% | 92.8% → 84.8% |
| development_before_2023 | 207 / 25 | 1.721 → 1.591 | 86.5% → 90.3% | 88.4% → 78.7% |
| since_2023 | 128 / 14 | 1.134 → 1.378 | 100.0% → 100.0% | 100.0% → 94.5% |
| since_2025 | 62 / 6 | 1.071 → 1.278 | 100.0% → 100.0% | 100.0% → 93.5% |
| covid | 26 / 3 | 14.808 → 14.451 | 34.6% → 34.6% | 15.4% → 30.8% |

Full JSON retains RMSE, bias, interval widths/scores, missing components, Kalman availability, hashes and paired quarter bootstrap uncertainty. Reused development comparisons are not independent holdout evidence.
