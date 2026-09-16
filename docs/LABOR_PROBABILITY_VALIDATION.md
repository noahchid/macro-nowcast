# Labor interval and probability validation

This is research on the saved item #13 cadence replay. It changes no production forecast, probability, interval, or calibration store. Models are not refitted. Payroll's 24-period residual intervals remain a candidate for further validation; the evidence does not support promoting a universal interval/probability method.

## Experiment

Use the cadence-only NFP and unemployment forecasts beginning 2019. At each forecast date, select errors for the same target and exact release horizon, with at most one observation per economic reference month. The historical outcome must have been released strictly before that forecast date; its reference month must precede the current target. Compare 12-, 24-, 36-period and expanding windows, requiring at least 12 distinct released periods.

Residual intervals and probabilities use `current forecast + historical(actual − forecast)`. The comparison baseline uses prior actual-outcome quantiles and empirical event frequencies. Quantiles are ordinary linear empirical 80%/90% quantiles, with no finite-sample coverage guarantee. Saved raw-bootstrap intervals are included unchanged. No raw-bootstrap probabilities are invented from interval endpoints.

All comparisons require complete method/window membership and finite scores on the same forecast-date/target/horizon keys; an entirely absent alternative row cannot silently shrink one denominator. Results retain availability counts. The table below uses weekday forecasts targeting the calendar-current month, since 2023, at 14 days before release: 41 distinct months per target. This cohort better resembles the live target schedule, but the error histories remain simulated release-horizon forecasts rather than observed production receipts. Same-day release exclusion is conservative, and calibration here refreshes at every forecast cutoff rather than only scheduled operational refresh dates.

## Payroll 24-period intervals

| 90% interval | Coverage | Mean width, thousand jobs | Winkler interval score |
| --- | ---: | ---: | ---: |
| Saved raw bootstrap | 82.9% | 298.2 | 520.9 |
| Exact-horizon residual, 12 periods | 78.0% | 306.2 | 503.7 |
| Exact-horizon residual, 24 periods | 95.1% | 408.3 | 488.8 |
| Exact-horizon residual, 36 periods | 92.7% | 1,016.4 | 1,088.2 |
| Expanding residual history | 100.0% | 1,454.9 | 1,454.9 |

Lower interval score is better because it penalizes excessive width and misses. The 24-period candidate improves this full-period score but requires wider intervals. At 7 days, its coverage is 91.2%; at 28 days it is 82.5%, below the nominal 90% target. Only three comparable one-day forecasts exist, so that horizon cannot establish reliability.

Recent results are less favorable. Since 2025 at 14 days, 17 months, 24-period coverage equals raw-bootstrap coverage at 88.2%; its score is 483.1 versus 432.6 for raw bootstrap. This fails a consistent recent-period improvement claim. Longer/expanding windows also retain large shock residuals, producing substantially wider intervals without a dependable general advantage.

## Unemployment coverage remains inadequate

At 14 days since 2023, the 24-period residual interval improves coverage from 53.7% to 78.0%, with width falling from 0.507 to 0.463 percentage points. The interval score improves from 1.513 to 0.860. However, coverage remains below 90%; the 24-period method covers 76.5% at 7 days and 80.0% at 28 days. Since 2025 its 14-day coverage is 82.4% versus 35.3% raw bootstrap across 17 months. This is meaningful evidence that the existing raw uncertainty distribution needs work, not evidence that the candidate is calibrated.

## Preset absolute-error rank alternative

An additional interval-only candidate uses the last 24 same-horizon absolute errors and the `ceil((n + 1) × level)` order statistic as a symmetric radius around the current forecast. Ranks beyond available history are unavailable; they are never clipped. This rule makes no coverage guarantee under dependent observations or regime changes, and it supplies no probability estimate.

At 14 days since 2023, unemployment coverage rises to 82.9%, still below 90%, with width 0.750 pp and interval score 1.016. The empirical signed-residual interval has coverage 78.0%, width 0.463 pp and a better score of 0.860. Since 2025, both candidates cover 82.4%; the absolute-rank interval is substantially wider (0.921 versus 0.419 pp) and scores worse (1.341 versus 0.850). Absolute-rank unemployment coverage is 85.3% at 7 days and 85.0% at 28 days over the full scoring period. The intervention improves raw-bootstrap coverage but does not resolve undercoverage.

Payroll absolute-rank coverage at 14 days is 97.6%, with width 535.1K and score 556.3, worse than the signed 24-period interval score of 488.8. Since 2025, its score is 432.0 versus raw bootstrap 432.6, based on only 17 months and wider intervals. This isolated small difference does not establish a promotion case.

## Event probabilities

Brier scores below use the same 41 comparable 14-day observations and 24-period histories. Lower is better.

| Event | Residual probability Brier | Prior event-frequency Brier | Positive events |
| --- | ---: | ---: | ---: |
| Payroll >200K | 0.253 | 0.222 | 17 |
| Payroll <100K | 0.158 | 0.131 | 7 |
| Payroll <0 | 0.053 | 0.044 | 2 |
| Unemployment >4.0% | 0.081 | 0.223 | 23 |
| Unemployment >4.5% | 0.037 | 0.017 | 0 |
| Unemployment >5.0% | 0.00004 | 0.009 | 0 |

Prior empirical event frequencies outperform the payroll residual probabilities at all three configured thresholds in this cohort; similar ordering holds at 7 and 28 days. The unemployment forecast adds useful discrimination for the 4.0% threshold, but results above 4.5% and 5.0% contain no positive events and cannot establish sensitivity to those events. A single universally preferred probability method is not supported.

## Reproduce and limitations

Run `python -m labor.backtest.probability_validation`. Outputs are isolated under `results/backtest/labor_probability_validation/`: 14,640 interval rows and 17,568 probability rows in deterministic compressed CSV files, paired CSV summaries, and input/code/config SHA256 receipts. Hashes are frozen before evaluation and verified afterward. The source cadence manifest is also hashed; its archived dependency comparison finds only a change to the daily workflow YAML, with no changed labor model or configuration hashes in that receipt. This remains an evaluation of saved cadence predictions, not a current live calibration claim. The configured thresholds and scoring policies are recorded in `report.json`.

The saved input has missing forecasts and no October 2025 unemployment outcome; these remain unsupported. Histories begin 2019. Repeated horizons for one reference month are dependent, and the recent sample is small. This experiment does not reconstruct actual forecast-run cadence, intraday availability, historical manual refits, or missing-value withdrawals discarded by the original vintage cache. No production promotion or recalibration is performed.
