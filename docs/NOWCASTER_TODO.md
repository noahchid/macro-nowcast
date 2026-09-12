# GDP and labor improvement backlog

Prioritized on 2026-09-11. Work one item at a time. Accuracy gains are hypotheses
until demonstrated on matching forecast dates; passing unit tests alone is not
an accuracy result.

- [x] **1. Labor production training policy — implemented and tested locally.** Separate the frozen
  evaluation cutoff (December 2022) from production fitting. Compare frozen,
  expanding, and rolling training windows for claims, unemployment, and payrolls.
  Record the effective training dates in the fitted bundle. Selected expanding
  training for the first correction; rolling windows remain candidates.
  See [results and release status](LABOR_TRAINING_POLICY.md). Medium effort.
- [x] **2. Labor predictor date alignment — implemented and tested locally.**
  Training and live features now use explicit calendar months with bounded,
  auditable missing-data carries. Observation-date guards added; historical
  release availability still requires vintage inputs under #4. User accepted the
  small accuracy regression on 2026-09-11; changes remain local. See [results and release
  status](LABOR_PREDICTOR_ALIGNMENT.md). Medium effort.
- [x] **3. GDP missing bridge forecasts in validation — repaired and tested locally.**
  The stale scored artifact had 348/348 missing bridge values; its source had
  none missing. Rebuilt replay also removes unreleased target values, uses emitted
  forecasts for weighting, and preserves the target across delayed releases.
  All seven components are present on all 361 rebuilt dates. See
  [results and limitations](GDP_BRIDGE_VALIDATION.md). Small–medium.
- [ ] **4. Release-vintage, horizon-specific scorecards for both systems.** Score
  first releases separately from revised outcomes and early-period forecasts
  separately from near-release forecasts. Include quarter-specific release dates
  in fitting/weight updates, and distinguish restated history using today's model
  from forecasts actually available then. Refresh GDPNow vintages for the 13 new
  replay dates absent from the cached benchmark grid. Large, staged infrastructure task.
- [ ] **5. GDP component forecasts from actual releases.** Attribute headline
  errors to consumption, investment, inventories, and trade; improve the largest
  contributors using existing monthly data before adding sources. Medium–large.
- [ ] **6. GDP high-frequency adjustment layer.** Investigate recurring residential
  investment clipping; compare on/off, scaling, feature contributions, and
  component skill. Do not merely widen safety caps. Medium.
- [ ] **7. Labor ensemble learning.** Preserve component forecast/error history
  across refits and compare adaptive weights with equal weights and simple
  payroll baselines. Medium.
- [ ] **8. Uncertainty calibration by horizon.** Evaluate coverage, interval width,
  and probability skill jointly; compare with simple frequency benchmarks.
  Medium. Changes to shared calibration require all system validation gates.
- [ ] **9. Operational monitoring and recovery.** Durable input/model snapshots,
  per-series expected-release checks, model-component/fallback/cap alerts,
  forecast-bias monitoring, and separation of refreshes from unnecessary refits.
  Include matching source hashes for trajectory/scored artifacts and surface replay
  exceptions/missing component counts. Medium.
- [ ] **10. GDP predictor and training-period alignment.** GDP bridge inference
  also selects latest nonmissing rows rather than exact forecast-relative quarters;
  audit missing-quarter behavior before changing the model. Kalman training slices
  monthly data through the prior quarter's start, unlike the quarterly factor
  panel; reconcile the intended cutoff and release availability. Track 57 missing
  Kalman forecasts in the rebuilt replay and separate warm-up from fit failures.
  Coordinate with #4 before accuracy tuning. Medium.

For each item: save the baseline, use identical forecast dates for comparisons,
check MAE/RMSE and bias plus recent/stress periods, retain uncertainty diagnostics,
and document whether evidence is developmental or genuinely prospective.

References: [BLS payroll revisions](https://www.bls.gov/web/empsit/cesnaicsrev.htm);
[Atlanta Fed GDPNow methodology](https://www.atlantafed.org/research-and-data/data/gdpnow/explainer).
