# Fed robustness checks

Fixed existing model and saved walk-forward predictions; no tuning or refitting.
Probability score is multiclass Brier (lower is better). Negative paired differences favor the observed-data model.
Each lead uses unique meetings; leads are never pooled. Moving blocks preserve local serial dependence.

| Lead (days) | Block (meetings) | Meetings | Brier difference vs prior | 95% bootstrap interval |
|---:|---:|---:|---:|---|
| 1 | 4 | 119 | -0.124 | [-0.239, -0.023] |
| 1 | 8 | 119 | -0.124 | [-0.266, -0.009] |
| 1 | 16 | 119 | -0.124 | [-0.256, 0.003] |
| 7 | 4 | 119 | -0.150 | [-0.272, -0.043] |
| 7 | 8 | 119 | -0.150 | [-0.300, -0.031] |
| 7 | 16 | 119 | -0.150 | [-0.294, -0.020] |
| 30 | 4 | 119 | -0.148 | [-0.265, -0.049] |
| 30 | 8 | 119 | -0.148 | [-0.298, -0.036] |
| 30 | 16 | 119 | -0.148 | [-0.301, -0.027] |

## Annual one-day performance

| Year | Meetings | Accuracy | Brier | Cuts / holds / hikes |
|---|---:|---:|---:|---|
| 2011 | 4 | 100.0% | 0.024 | 0 / 4 / 0 |
| 2012 | 7 | 100.0% | 0.060 | 0 / 7 / 0 |
| 2013 | 8 | 100.0% | 0.031 | 0 / 8 / 0 |
| 2014 | 8 | 100.0% | 0.151 | 0 / 8 / 0 |
| 2015 | 8 | 87.5% | 0.260 | 0 / 7 / 1 |
| 2016 | 8 | 87.5% | 0.179 | 0 / 7 / 1 |
| 2017 | 8 | 62.5% | 0.391 | 0 / 5 / 3 |
| 2018 | 8 | 50.0% | 0.746 | 0 / 4 / 4 |
| 2019 | 8 | 62.5% | 0.592 | 3 / 5 / 0 |
| 2020 | 7 | 71.4% | 0.427 | 0 / 7 / 0 |
| 2021 | 8 | 100.0% | 0.050 | 0 / 8 / 0 |
| 2022 | 8 | 100.0% | 0.024 | 0 / 1 / 7 |
| 2023 | 8 | 37.5% | 0.682 | 0 / 4 / 4 |
| 2024 | 8 | 50.0% | 0.403 | 3 / 5 / 0 |
| 2025 | 8 | 87.5% | 0.269 | 3 / 5 / 0 |
| 2026 | 5 | 80.0% | 0.191 | 0 / 5 / 0 |

## One-day outcome performance

| Outcome | Meetings | Recall | Brier |
|---|---:|---:|---:|
| cut | 9 | 22.2% | 0.926 |
| hike | 20 | 60.0% | 0.467 |
| hold | 90 | 88.9% | 0.189 |

Intervals reflect this historical sample and block choice, not all possible regimes. Annual groups are small and descriptive; they are not tuning folds.
Nowcast and futures comparisons still require genuine saved pre-decision forecasts. No historical three-way validation is fabricated.
Research status retained: weak cut recall and regime sensitivity preclude treating the meter as a validated probability forecast.
