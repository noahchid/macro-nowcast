# GDP missing-model weight correction

When the Kalman forecast is unavailable, the saved legacy headline sometimes retained its positive weight while summing only bridge and factor contributions. The point forecast was therefore pulled toward zero. The available-model counterfactual is:

`(bridge_weight × bridge + factor_weight × factor) / (bridge_weight + factor_weight)`

This report changes only that point calculation in saved experiment rows. It does not refit models, recompute historical weight learning, rebuild calibration, or rerun the full nowcast pipeline.

## Saved-panel evidence

Input: `results/backtest/gdp_hf/baseline.csv`. Of 370 saved rows, 58 have no Kalman forecast; 32 also retain a positive Kalman weight and are affected. All 32 affected dates are in the four 2017 quarters. The primary predictive cohort excludes nine release-day/post-release rows, leaving 361 dates.

| Primary cohort | Dates | MAE before → corrected | RMSE before → corrected | Bias before → corrected |
| --- | ---: | ---: | ---: | ---: |
| All strict prerelease dates | 361 | 2.455 → 2.321 | 5.210 → 5.168 | −0.527 → −0.338 |
| Affected dates | 32 | 2.186 → 0.675 | 2.360 → 0.795 | −2.186 → −0.059 |
| Excluding 2020-Q1 through Q3 | 335 | 1.497 → 1.352 | 2.035 → 1.915 | −0.276 → −0.073 |
| Since 2023 | 128 | 1.134 → 1.134 | 1.392 → 1.392 | −0.453 → −0.453 |

Values are GDP growth percentage points. The largest point adjustment is 3.068 pp. This is a correction of inconsistent point weighting, not evidence from 32 independent macro outcomes: the affected dates span only four quarters. The legacy experiment uses revised inputs with assumed release lags. The available later release-vintage and simulated-cadence panels each have no missing Kalman forecasts, so this counterfactual does not change their points.

## Bootstrap intervals and mechanical conditional recentering

The saved bootstrap mixture already normalized the available models' draw weights. Preserve those saved interval endpoints; shifting them by the point correction would change a different calculation.

| Strict prerelease cohort | Saved bootstrap coverage | Saved conditional coverage |
| --- | ---: | ---: |
| All 361 dates | 87.5% | 87.3% |
| Affected 32 dates | 100.0% | 50.0% |

A separate mechanical check shifts conditional lower/upper bounds by the point adjustment while holding their original widths fixed. Conditional coverage rises from 87.3% to 91.7% over all 361 dates and from 50.0% to 100.0% on the 32 affected dates; widths remain 8.465 pp overall and 4.414 pp on affected dates. The affected conditional intervals were symmetric about the old point within floating-point tolerance. Some unaffected intervals have asymmetric centers (maximum midpoint offset 0.154 pp); the check preserves that offset instead of assuming universal symmetry.

This is a mechanical center change, not newly fitted calibration. Saved bootstrap intervals remain untouched. A causal calibration-state replay is outside this experiment.

## Reproduce

Run `python -m gdp.backtest.missing_model_report`. Outputs go only to `results/backtest/gdp_missing_model_weights/`: corrected saved panels, paired point metrics, saved and mechanically recentered conditional interval metrics, original 370-row grid metrics for comparison, and a report containing input/source SHA256 hashes. Each panel retains its original `actual_advance` first-release outcome values. No network, model refits, or production writes are performed.

The report verifies that each affected saved point actually equals the old unnormalized sum, rejects incompatible or already-corrected input, and requires finite nonnegative weights with positive available mass. Focused tests verify the correction, unchanged intervals, zero-weight behavior, and rejection of mismatched saved points.

## Runtime correction and limits

Both two- and three-model point combiners normalize finite model weights. The
live point and bootstrap mixture share one effective-weight decision. NaN and
infinite points are excluded, even if stale finite samples exist. Invalid or
negative weights do not participate; if all available stored weights are zero or
invalid, the available models receive equal weights. Stored learned weights are
not mutated when a model is temporarily unavailable.

If a positively weighted point has no finite predictive samples, its point remains
in the forecast but bootstrap uncertainty is marked unavailable. It is not silently
dropped only from the interval. The GDP probability helper returns no probabilities
for entirely unavailable draws, rather than falsely reporting zero probabilities.
A separate valid error-based interval can still be used by the daily pipeline.
Effective weights, finite sample counts and distribution status are recorded in
forecast receipts and new trajectory rows.

Mixtures filter nonfinite draws and use deterministic largest-remainder allocation
to return exactly the requested ensemble sample count. Finite sample allocations
approximate the continuous weights to within one draw per model; finite bootstrap
means need not equal model points exactly. Existing saved bootstrap endpoints in
the counterfactual report are not regenerated with this allocation change.

The older alignment-attribution tool explicitly preserves pre-#16 arithmetic to
reproduce its archived inputs. That historical reproduction is separate from the
corrected runtime. Further calibration-state/versioning validation remains #24,
and broader accuracy/uncertainty blockers #19/#21 are unchanged. No production
model, calibration store, report email or deployment was changed in this task.

The configuration records the new ensemble-availability policy, so the existing
configuration-hash refit gate opens on deployment even if the latest GDP target
vintage is unchanged. This task does not run that refit. Matching historical
calibration state still needs the #24 work; mechanical recentering alone is not
used as a calibration promotion decision.

Validation: **760 full-suite tests passed**, with 14 existing dependency
warnings. After final bridge-component and two-model-regime guards, **54 focused
tests passed**, covering ensemble math, live/quarterly membership, report metrics,
historical attribution, and the production refit gate. The older quarterly
backtest's Kalman inference-panel/sample-target audit is recorded under #24;
this change fixes its weight membership, not its full historical timing contract.
