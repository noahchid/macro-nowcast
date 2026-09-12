# GDP predictor and training-period alignment

Item #10, implemented and evaluated locally. No production model bundle or email
was changed. Cached-data comparisons use revised historical inputs with approximate
publication lags; they are development evidence, not a complete vintage backtest.

## Calendar-quarter features

Bridge training now inserts missing calendar quarters before constructing lags.
Inference resolves each feature relative to the requested target quarter, using
the same source-column lookup as training. Future rows cannot change a historical
forecast. Non-release features may explicitly carry one quarter by default, with
the expected and used quarter recorded; older values remain missing. Direct
quarterly-release predictors never carry and retain their configured proxy-model
fallback. A per-predictor `max_carry_quarters` can impose a stricter bound.

The paired component screen reproduces the previous bridge forecast to floating
point precision on all 370 existing replay rows. Calendar alignment leaves those
forecasts unchanged: the tests cover missing-quarter and future-row cases that
this historical grid does not exercise. Every component remains available on the
existing grid. Feature audits record 7,745 exact-quarter selections and 25 bounded
carries. This is a correctness improvement, not a measured accuracy gain.

The factor forecast also selects the requested quarter, allowing at most one
prior-quarter proxy when current-quarter indicators are not yet available.
Kalman point and interval requests receive the same explicit target quarter.
Daily forecast receipts and replay rows retain alignment diagnostics. Empty
resampled factor quarters cannot masquerade as observed data; partial indicator
coverage is recorded separately from the date-alignment status.

## Production training cutoff

The previous quarterly updater used the historical evaluation start, 2015Q1, as
its bridge/factor/HF training cutoff. Read-only inspection confirmed that all seven
production bridges and the factor model still ended there, while the Kalman
model used data through September 2026.

Production now uses expanding history from configured `train_start` through the
latest finite, actually retrieved completed GDP quarter. All four layers share
that cutoff; monthly Kalman training ends at that quarter's end. The evaluation
start remains an evaluation setting. Production may use an actual retrieved on
release day; retrospective replay still requires its explicit release-date mask.
No release calendar is inferred from a revised historical file.

Bundles record requested training bounds, observed target coverage and actual
bridge/factor fitted samples. The refit gate includes the training policy,
configuration, cutoff and historical target checksum; old frozen bundles and
revised older targets cannot silently retain an obsolete fit. Existing COVID
coefficient-fitting semantics are unchanged: exclusions clean residual stores,
rather than removing those quarters from coefficient estimation.

## Kalman diagnosis

The 58 missing forecasts in the older extended replay were not warm-up or failed
fits. Applying the fitted model discarded its EM-estimated initial state, creating
GDP predictions in the millions that the existing sanity bound correctly rejected.
The apply call also failed to preserve the mixed-frequency column contract.
Historical target conditioning and the requested quarter's end need to be explicit;
using the last monthly prediction can target the wrong point in the quarter.

Legacy Kalman bundles lack the required fitted-history metadata and require a
refit; the new production training signature forces that first refit.

A separate defect drew Kalman interval samples from its training-state distribution
while the point forecast used updated monthly inputs. The corrected interface uses
the same current target distribution for both. Apply failures are explicit missing
forecasts with diagnostic reasons, not silently substituted training predictions.

## Integrated replay and decision

The final replay contains 370 matched dates across 42 quarters, with all bridge,
factor, Kalman and headline forecasts finite. All 58 formerly missing Kalman
forecasts recover. Scoring excludes nine release-day/post-release rows, leaving
361 dates (335 outside COVID).

| Headline MAE, GDP percentage points | Previous replay | Corrected replay |
| --- | ---: | ---: |
| All prerelease dates | 2.455 | 2.441 |
| Excluding COVID | 1.497 | 1.509 |
| Before 2023, excluding COVID | 1.721 | 1.591 |
| Since 2023 | 1.134 | 1.378 |
| Since 2025 | 1.071 | 1.278 |

**The results do not justify deployment as an accuracy improvement.**
Recent deterioration is material: the paired-quarter bootstrap 95% interval for
the since-2023 MAE increase is approximately +0.075 to +0.448 points. This is a
reused development comparison, not an independent holdout or a correction for
serial dependence/model selection. Saved decomposition leaves recent bridge and
factor points unchanged; using corrected Kalman points with old weights reproduces
nearly all the recent headline deterioration. Merely restoring forecast availability
does not establish forecasting skill.

Both baseline and candidate conditional intervals are recomputed under the same
release-causal policy from item #8. Non-COVID conditional 90% coverage falls from
92.8% to 84.8%; bootstrap coverage rises from 91.6% to 94.0%. The full comparison
retains width, interval score, RMSE, bias, horizons and sample counts. Production
normally prefers its pooled OOS interval, so these replay bands are not a claimed
measurement of emailed interval coverage. Re-selection and uncertainty validation
are now explicit follow-up #21 before promotion.

The stability check rejects fitted three-month GDP distributions outside the
existing ±50 sanity bound, or with invalid variance, and retries the existing
simpler specifications. This repairs two additional unstable historical quarters
without selecting against their actual outcomes. Internal missing calendar months
are preserved so state transitions cannot skip time; this robustness fix leaves
all 370 cached training windows unchanged.

## Validation

**617 tests pass**, with 14 existing dependency deprecation warnings. Tests cover
calendar gaps, future rows, bounded carries, explicit target propagation, shared
production bounds, historical target revisions, failed Kalman application, matched
point/sample distributions and unstable-fit retries. Model and GDP input cache
hashes remain unchanged from item #9; research fits were in memory. No production
refit, email or deployment was run.

## Evidence and remaining work

On the strict pre-release comparison (361 dates, 335 outside COVID), moving
only the bridge/HF fit from the frozen 2015 cutoff to expanding history changes
fixed-other-model headline MAE from 1.518 to 1.497 outside COVID and from 1.212 to
1.134 since 2023. Bridge-only recent MAE improves from 2.583 to 1.832, but its
longer non-COVID MAE worsens from 1.919 to 2.032. These mixed results do not support
a claim that expanding history wins in every period.

The component screen compares frozen and expanding bridge fits while holding
factor/Kalman predictions and ensemble weights fixed. It isolates the bridge
training-policy effect; it is not a reconstruction of the historical email or a
full production accuracy comparison. See the saved artifacts in
[the saved comparison](../results/backtest/gdp_alignment/integrated_report.md)
and its adjacent JSON/CSV artifacts for hashes, paired rows and timing exclusions.

Full input vintages remain #12, replay/production cadence fidelity remains #13,
and missing-model ensemble weight consistency remains #16. This work does not
retune ensemble weighting or calibration thresholds to improve its results.
