# Fed robustness checks

Fixed existing model and saved walk-forward predictions; no tuning or refitting.
Probability score is multiclass Brier (lower is better). Negative paired differences favor the observed-data model.
Each lead uses unique meetings; leads are never pooled. Moving blocks preserve local serial dependence.

| Lead (days) | Block (meetings) | Meetings | Brier difference vs prior | 95% bootstrap interval |
|---:|---:|---:|---:|---|
| 1 | 4 | 119 | -0.125 | [-0.237, -0.025] |
| 1 | 8 | 119 | -0.125 | [-0.263, -0.012] |
| 1 | 16 | 119 | -0.125 | [-0.251, -0.003] |
| 7 | 4 | 119 | -0.147 | [-0.265, -0.041] |
| 7 | 8 | 119 | -0.147 | [-0.291, -0.031] |
| 7 | 16 | 119 | -0.147 | [-0.284, -0.020] |
| 30 | 4 | 119 | -0.146 | [-0.260, -0.048] |
| 30 | 8 | 119 | -0.146 | [-0.293, -0.035] |
| 30 | 16 | 119 | -0.146 | [-0.295, -0.027] |

## Annual one-day performance

| Year | Meetings | Accuracy | Brier | Cuts / holds / hikes |
|---|---:|---:|---:|---|
| 2011 | 4 | 100.0% | 0.022 | 0 / 4 / 0 |
| 2012 | 7 | 100.0% | 0.053 | 0 / 7 / 0 |
| 2013 | 8 | 100.0% | 0.035 | 0 / 8 / 0 |
| 2014 | 8 | 100.0% | 0.132 | 0 / 8 / 0 |
| 2015 | 8 | 87.5% | 0.248 | 0 / 7 / 1 |
| 2016 | 8 | 87.5% | 0.188 | 0 / 7 / 1 |
| 2017 | 8 | 62.5% | 0.403 | 0 / 5 / 3 |
| 2018 | 8 | 50.0% | 0.729 | 0 / 4 / 4 |
| 2019 | 8 | 62.5% | 0.588 | 3 / 5 / 0 |
| 2020 | 7 | 71.4% | 0.417 | 0 / 7 / 0 |
| 2021 | 8 | 100.0% | 0.035 | 0 / 8 / 0 |
| 2022 | 8 | 100.0% | 0.046 | 0 / 1 / 7 |
| 2023 | 8 | 37.5% | 0.703 | 0 / 4 / 4 |
| 2024 | 8 | 50.0% | 0.410 | 3 / 5 / 0 |
| 2025 | 8 | 87.5% | 0.277 | 3 / 5 / 0 |
| 2026 | 5 | 80.0% | 0.182 | 0 / 5 / 0 |

## One-day outcome performance

| Outcome | Meetings | Recall | Brier |
|---|---:|---:|---:|
| cut | 9 | 22.2% | 0.933 |
| hike | 20 | 60.0% | 0.506 |
| hold | 90 | 88.9% | 0.179 |

Intervals reflect this historical sample and block choice, not all possible regimes. Annual groups are small and descriptive; they are not tuning folds.
Nowcast and futures comparisons still require genuine saved pre-decision forecasts. No historical three-way validation is fabricated.
Research status retained: weak cut recall and regime sensitivity preclude treating the meter as a validated probability forecast.
