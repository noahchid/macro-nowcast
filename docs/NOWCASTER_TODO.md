# GDP, labor and inflation improvement backlog

**Deployment status — 2026-09-17:** the accumulated correctness/infrastructure
batch through #25 is deployed and verified, including two fixes found during
release checks. Historical “local/not deployed” notes below describe the state
when those experiments were completed. Research-only replacement models remain
unpromoted. See [deployment verification](DEPLOYMENT_2026_09_17.md).

**Not yet deployed (as of 2026-09-27):** #36–#39, #43, #28 and the #26/#42 research
progress live only on branch `research/gdp-hf-inflation-audit` (7 commits ahead of
`main`). Production core CPI therefore still excludes energy only, not food (#36).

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
- [x] **4. Release-vintage, horizon-specific scorecards — implemented locally.**
  First and latest cached outcomes, release horizons, timing exclusions, sample
  periods, model failures, and provenance are explicit. Payroll/unemployment
  configured models now have true input-vintage replays; GDP has release-aware
  training/weights and refreshed GDPNow benchmarks. Immutable daily receipts and
  input/model snapshots are wired for future observed forecasts. See
  [results and remaining coverage](RELEASE_VINTAGE_SCORECARDS.md). Full GDP input
  vintages and configured claims replay are explicit follow-ons #12/#11.
- [x] **5. GDP component forecasts from actual releases — implemented locally.**
  Added reconciled component-error attribution; selected dollar-change trade and
  a real-PCE goods predictor after full paired replay. Legacy proxy models remain
  explicit fallbacks before actual releases arrive. Current-quarter monthly data
  now survives the live GDP join. Inventory acceleration remains experimental.
  See [results and limitations](GDP_COMPONENT_RELEASES.md). Medium–large.
- [x] **6. GDP high-frequency adjustment layer — evaluated and instrumented locally.**
  Retained the existing policy: off, half-strength, and selective disabling do not
  improve broad-sample headline accuracy. Residential saturation is traced to the
  yield-curve feature; its safety cap remains unchanged. Added per-feature/raw/cap
  diagnostics, reproducible comparisons, finite-input guards, and serialized
  experimental scaling. See [results and limitations](GDP_HF_ADJUSTMENTS.md).
  Estimation improvements remain a separate follow-on under #17.
- [x] **7. Labor ensemble learning — implemented and evaluated locally.**
  Dated OLS/ridge receipts and first-release paired errors survive daily runs and
  refits, with automatic conditional PAYEMS-vintage refresh and shadow weights.
  Retained equal weights: adaptive recent gains reverse in development/stress.
  Fixed one-child bootstrap consistency. See [results and limitations](LABOR_ENSEMBLE_LEARNING.md).
  Simple payroll benchmarks remain follow-on candidates under #18.
- [x] **8. Uncertainty calibration by horizon — evaluated and corrected locally.**
  Saved release-causal 80/90% coverage, width, interval-score and probability
  comparisons with common grids and simple outcome-frequency baselines. Repaired
  GDP conditional timing and invalid-band fallback; fixed inflation's false-PASS
  gate verdict. No new policy promoted: payroll24month intervals are promising,
  but unemployment coverage and probability skill remain insufficient. Shared
  calibration math unchanged. See [evidence and gate status](HORIZON_CALIBRATION.md).
- [x] **9. Operational monitoring and recovery — implemented locally.**
  Added per-series cadence checks, model/fallback diagnostics, immutable operational
  receipts, observed-only bias alerts, atomic model saves, and refit receipts that
  separate source refresh from fitting. Strengthened signal/model health checks
  and replay/scoring hashes. See [behavior and limitations](OPERATIONAL_MONITORING.md).
  Long-term blob retention remains #14; newly found source issues are #20.
- [x] **10. GDP predictor and training-period alignment — corrected locally.**
  Calendar-quarter bridge features and bounded, audited carries replace positional
  lookups. Removed the production bridge/factor/HF cutoff frozen at 2015Q1;
  all layers now share expanding completed-quarter training bounds. Repaired
  Kalman initialization, mixed-frequency application, target-quarter selection,
  point/sample consistency and unstable-fit recovery. Calendar fixes preserve the
  existing bridge replay; integrated recent accuracy regresses, so this is not an
  accuracy promotion. See [evidence and limitations](GDP_PERIOD_ALIGNMENT.md).
  Model-selection follow-up #21 is required before promoting the revised forecasts.

- [x] **11. Claims training-feature leakage and vintage replay — corrected locally.**
  Removed target-week MA4 leakage and same-release continued-claims leakage;
  aligned inference to explicit Saturday targets and calendar weeks. Legacy fits
  require upgrade and old claims calibration is quarantined. Replayed 609 first
  releases at four lead times. Corrected core accuracy regresses and simple
  baselines win; financial inputs remain experimental. See
  [evidence and limitations](CLAIMS_CAUSAL_TRAINING.md). Follow-up #22 blocks
  promotion of revised claims forecasts.
- [x] **12. GDP predictor/component vintage histories — implemented locally.**
  Cached and verified all 46 source histories, rebuilt as-of monthly/component/HF
  inputs and training, and preserved the 370-date grid. Scored 361 prerelease
  forecasts, plus a revised-values-on-available-dates control. Ex-COVID MAE moves
  1.509→1.531; since-2025 deterioration is larger. Early dollar/spread archive
  gaps and three missing government-component forecasts remain explicit. See
  [coverage, evidence and limitations](GDP_INPUT_VINTAGES.md). No accuracy
  promotion; #21 remains a blocker. Retrieval issues added under #23.
- [x] **13. Production cadence and interval-policy reconstruction — evaluated locally.**
  Simulated actual weekday/15th target gates and Thursday claims fits, with fresh
  inference inputs and explicit target/weekday eligibility. Point differences
  are small; cadence does not explain the major accuracy problems. Reconstructed
  production interval methods on released matching-cadence errors without loading
  future legacy stores; unemployment coverage remains poor and payroll bands
  become too wide. Diagnosed the four monthly gaps and absent October 2025
  unemployment without fabricating outcomes. See [evidence and limits](PRODUCTION_CADENCE_REPLAY.md).
  Exact historical email replication remains unsupported; prospective calibration
  provenance/emission-grid work is now #24; accuracy follow-ons are #29/#31/#32.
- [ ] **14. Durable forecast snapshot retention — deferred future improvement.**
  Added immutable S3-compatible upload, checksum-verified recovery and daily
  workflow integration, with offline corruption/retry/cache-eviction tests.
  Bucket/credentials are not configured; no remote upload, recovery drill or
  deployment has occurred. The cache and GitHub Release assets are the active
  retention mechanism. See [setup, guarantees and recovery](DURABLE_FORECAST_ARCHIVE.md).
  Deferred by user on 2026-09-13; no storage account is needed for current
  forecasting or scoring saved predictions. Revisit destination setup and a
  verified upload/recovery drill when exact long-term reruns become a priority.

- [x] **15. GDP source identity and release-frequency contracts — completed locally.**
  Corrected sales/orders/employment aliases while preserving their FRED series;
  migrated cached columns without duplicate factors and gated old saved models
  on a complete refit. Fiscal growth is now computed quarterly before expansion;
  approximate replay gates the whole reference quarter, while vintage replay
  uses actual release dates. Shared and standalone refresh paths agree and fresh
  revisions cannot be overwritten by cached quarterly repeats.
  Tested the government backup on 12 released-input dates: it restores three
  December forecasts but misses the contraction badly, so it remains research-only.
  See [evidence and migration requirements](GDP_SOURCE_CONTRACTS.md).
- [x] **16. GDP missing-model weight and distribution consistency — corrected locally.**
  Point forecasts and predictive mixtures now normalize over the same finite
  model forecasts; missing uncertainty is reported explicitly rather than
  silently changing membership. Added effective-weight audit and exact draw counts.
  On 32 affected legacy dates (four 2017 quarters), MAE falls 2.186→0.675 pp;
  newer vintage/cadence panels have no affected points. Saved bootstrap intervals
  stay unchanged; mechanical fixed-width conditional recentering improves coverage,
  but no recalibration or full historical refit is claimed. See
  [paired accuracy and interval evidence](GDP_MISSING_MODEL_WEIGHTS.md).

- [x] **17. GDP HF training and ragged-quarter validation — implemented/evaluated locally.**
  Fixed component-specific complete-case standardization and removed feature-prefix
  fallback; new fits suppress the entire nudge when a trained feature is missing.
  Built a cached-vintage OOS panel covering 706 dates across all four horizons,
  with released labels and unique-quarter training. Compared expanding, rolling20
  and causally gated policies. Recent services/net-export candidates improve;
  goods/residential fail the gate and nonresidential lacks enough joint history.
  No causal candidate promoted; production caller's legacy residual provenance
  remains explicit. See [results and limits](GDP_CAUSAL_HF_TRAINING.md); #26 owns
  deployment/cadence validation and sparse-source follow-up.

- [x] **18. Robust payroll baselines and blends — evaluated locally.**
  Compared six baselines, 25%/50% blends and a causal 24-month gate on 366
  paired release-vintage dates. Recent 25% blend MAE improves 96.25K→88.03K,
  but full-sample MAE worsens 494.80K→522.94K; no forecast promotion.
  Prospective shadow capture is wired locally, not deployed or collected yet.
  See [results and limits](PAYROLL_BASELINES_BLENDS.md); #27 owns follow-through.

- [x] **19. Calibration probability regressions and promotion evidence — evaluated locally.**
  Tightened the inflation gate to a shared finite cohort and corrected its
  climatology training cutoff; all 69 rows remain and the same three Brier
  thresholds fail. No replacement policy passes every threshold. Tested labor
  interval-only alternatives separately from probabilities on the cadence grid;
  payroll event frequencies still outperform residual probabilities, while
  uncertainty evidence remains horizon/regime dependent. Audited stale GDP
  calibration compatibility. No policy promoted; current-model/first-release
  gate rebuilds remain #24/#28 and unemployment follow-through #29.
  See [results and limits](PROBABILITY_CALIBRATION_EVIDENCE.md).

- [x] **20. External-source freshness and provenance — implemented locally.**
  Electricity now fetches through FRED independently of the EIA key and retains
  monthly source dates through daily forward-fill/parquet updates. Predictor,
  email and operational freshness use those dates; legacy metadata is unknown
  until refreshed. Calendar-gap YoY calculation repaired. Unused ZORI retired
  from automatic loading/monitoring; historical loader retained and obsolete
  13-month report label removed. No deployment or live cache refresh performed.
  See [details](EXTERNAL_SOURCE_PROVENANCE.md); #30 tracks input suitability.

- [x] **21. GDP aligned Kalman performance and uncertainty — evaluated locally.**
  Refit default and simpler one-factor models on current-contract dated vintages
  and scheduled training snapshots: 84 dates, 42 quarters, two horizons. Recent
  later-horizon Kalman MAE improves 1.383→1.278 pp, but shock performance and
  uncertainty do not improve consistently. No production promotion. Fixed the
  older quarterly backtest's training-quarter boundary and made prediction/sample
  targets explicit. See [results](GDP_KALMAN_VALIDATION.md); #31 owns current
  headline integration, parameter/revision uncertainty and promotion evidence.

- [x] **22. Claims model selection and horizon uncertainty — evaluated locally.**
  Tested 104/260-week fits, baselines, a fixed blend and a zero floor on 2,436
  vintage forecast dates. Rolling104 improves recent one-day MAE 19.48K→8.88K
  but produces explosive shock-period forecasts; no promotion. Financial inputs
  lose to a core model fitted on exactly the same training weeks. Matching-error
  bands improve long-horizon coverage but not every horizon. Missing release-gap
  forecasts remain explicit. See [results](CLAIMS_SELECTION_VALIDATION.md);
  #32 owns recursive stability, baseline/uncertainty and source-wiring validation.

- [x] **23. Apply complete-vintage retrieval contracts to other archives.**
  Completed local migration and read-only audit: shared paginated/split retrieval,
  missing-release preservation, hash-bound receipts and explicit legacy warnings
  across GDP/labor/Fed consumers. Inventory: 71 caches, 46 verified and 25 legacy
  unverified; no cache refresh or production deployment. Full suite: 825 passed.
  See [vintage cache contracts](VINTAGE_CACHE_CONTRACTS.md). Staged old-cache
  refresh and scorecard rebuild remain #33; retention/storage remains #14.

- [x] **24. Versioned calibration and actual emission-grid validation — local foundation/audit.**
  Added timestamped immutable successful-fit versions (including claims),
  forecast compatibility IDs, automatic observed-error shadow ingestion and
  strict version/horizon/availability selection. GDP EWMA is now date-aware
  and same-day reruns do not repeatedly advance it. Audited the full weekday
  current-target grid and separated retrospective GDP fitting from a released-
  history reconstruction. 834 tests passed; no calibration promotion/deployment.
  **Historical daily calibration remains unvalidated:** sparse saved panels and
  zero local observed receipts cannot supply the full grid. Keep that work in
  #34 rather than backdating legacy state. See
  [versioned calibration evaluation](VERSIONED_CALIBRATION.md).
  Coordinate with retention #14, vintage refresh #33 and uncertainty #19/#21/#22.

For each item: save the baseline, use identical forecast dates for comparisons,
check MAE/RMSE and bias plus recent/stress periods, retain uncertainty diagnostics,
and document whether evidence is developmental or genuinely prospective.

References: [BLS payroll revisions](https://www.bls.gov/web/empsit/cesnaicsrev.htm);
[Atlanta Fed GDPNow methodology](https://www.atlantafed.org/research-and-data/data/gdpnow/explainer).

- [x] **25. GDP government fallback accuracy and fiscal-contract validation.**
  Completed 361-date/42-quarter component screen and 87-date full bridge/factor/
  Kalman/HF refits using actual archived releases and native fiscal frequency.
  Lagged-fiscal backup improves the three missing-input dates from 5.955 to
  5.331 pp component MAE, but bounded last-released growth does better (5.029).
  Headline MAE moves only 2.5228 to 2.5175 pp; all gains are one quarter.
  Paired interval metrics are unchanged. No promotion/deployment. The approximate
  120-day rule withholds the latest already-released fiscal reference on 333/361
  dates, so it remains unsuitable for causal validation. 839 tests passed.
  See [government validation](GDP_GOVERNMENT_VALIDATION.md). Broader government
  shock robustness and stronger archival source tests are #35; daily calibration
  remains #34.

- [x] **26. GDP causal HF promotion and archive coverage — closed; production kept.** Item #17's causal
  screen is research-only; replace the production in-sample-residual/completed-quarter
  training caller only after prospective or matching-cadence component, headline,
  interval and probability validation. Version horizon-specific states and gate
  receipts; compare candidates on shared validation denominators. Investigate
  archived credit-spread coverage (nonresidential has at most 11 eligible late-horizon
  quarters against a 16-quarter minimum), and sparse early goods/trade baselines,
  without fabricating old releases or lowering the gate to force activity.
  Preserve development/holdout separation and coordinate with #21/#23/#24.
  September 17: shared-date gates, hashed horizon-specific research states and
  archive diagnostics implemented; promotion remains pending. See
  [progress and remaining gates](GDP_HF_PROMOTION_PROGRESS.md).
  September 30: three-arm headline replay (370 dates, first release). Production's
  HF layer beats both no HF (2.548 vs 2.585 MAE) and the causal candidate as a
  replacement (2.571; since 2023 1.435 vs 1.432, RMSE 1.808 vs 1.819). The
  candidate adjusts only services/net exports. Closed by user decision; no shadow.

- [ ] **27. Payroll blend prospective validation and source-specific capture.**
  Item #18's recent baseline/blend gains do not generalize across the shock;
  the causal gate's small overall gain remains uncertain. Collect observed
  baseline/model receipts after deployment, pair with first-release outcomes,
  and validate unchanged candidate policies on untouched/cadence-matched data.
  Preserve source-specific PAYEMS reference/retrieval metadata: union-index
  cache padding currently cannot be distinguished from explicit missing source
  observations, so shadows conservatively withhold some valid two-step dates.
  Evaluate intervals/probabilities separately before any blend promotion;
  coordinate with #19/#23/#24 and do not count restated receipts as prospective.

- [x] **28. Inflation first-release probability validation and rare-event evidence — implemented and evaluated locally.**
  Archived ALFRED release vintages for all 36 configured series (36/36 verified)
  and rebuilt the predictor panel, 422 certified first-release headline/core
  targets and every item target from release events, with date-only values
  available the next New York day and verified BLS timestamps used where they
  cover the month. Replayed two model/config-stamped panels at the production
  refit cadence (frozen December 2022 policy 2023-01→2026-08; causal expanding
  2019-01→2026-08 for rare-event coverage) and fit calibration only on strictly
  released error pairs. Release-causal probabilities beat the in-sample
  bootstrap at the >3.5/>4.0 tails in both panels but lose at 2.5–3.0; the
  isotonic layer cannot even be fitted at production cadence (identity for 100%
  of production-panel rows, 22% active when expanding); 90% conformal coverage
  fails everywhere (77–79%) and points beat both persistence baselines.
  **No promotion.** Near-term scorecards no longer compare the twelve-month
  Cleveland expectation against a one-month nowcast, the monthly OOS card now
  benchmarks one-month persistence, and per-item persistence baselines are part
  of the evidence. 924 tests passed. See
  [implementation, evidence and limitations](INFLATION_RELEASE_CAUSAL_PROBABILITY.md).
  Remaining promotion work is #44.

- [ ] **29. Unemployment interval robustness and prospective calibration.**
  Item #19 compares signed residual intervals and symmetric absolute-error rank
  intervals on dated same-horizon histories. Validate coverage together with
  width and interval score across recent/stress periods and actual emission
  horizons before replacing the current bands. Preserve separate event-probability
  policies; zero observed events above 4.5%/5% cannot establish tail reliability.
  Rebuild evidence when models/cadence change and use observed compatible receipts
  as they accumulate under #24; sparse one-day samples cannot justify promotion.
  November 12 (#47): ported claims-based move/ΔUNRATE challengers do not beat
  climatology or no change release-causally, but the replay shows the production
  bridge is biased +0.22 pp since 2023 (+0.31 pp recent 24 months; MAE 0.24 vs
  0.10 for no change), so its implied move probabilities put 85–98% on "up".
  Bias/anchoring of the production point should be tested alongside the bands.
  November 12 (#50): root cause is levels mean reversion (AR coefficient <1 pulls
  toward the ~5.7% sample mean; post-2022 sentiment/temp-help/quits levels no
  longer offset it). Pre-registered gate promoted causal shrinkage toward the
  latest print (w=0.06 now) with bands/probabilities recalibrated on its own
  released errors: since-2023 MAE 0.251→0.119, 90% coverage 50%→88%, threshold
  Brier 0.104→0.030; no stress loss. Still open here: residual +0.06–0.08 pp bias,
  80% band undercoverage (72%), monthly state refresh, and tail (>4.5/>5.0)
  reliability, which has no post-2021 events. See [results](LABOR_UNEMPLOYMENT_BIAS.md).

- [x] **30. Electricity average-price versus CPI-index predictor validation — evaluated; kept average price.**
  Item #20 confirmed APU000072610 is an average price per kWh. Its official
  source notes recommend CPI indexes for measuring changes over time. Compare
  an appropriate electricity CPI index with the existing average-price YoY input
  using matching first-release vintages, source dates and forecast horizons.
  Assess energy and headline accuracy before changing the predictor; do not
  infer model improvement merely from fixing source metadata. Coordinate with
  inflation vintage/calibration work #28.
  September 29: pre-registered release-causal replay, identical except for the
  electricity input. Energy MAE 1.493→1.507 (production policy) and 1.754→1.712
  (expanding); production-policy headline 0.231→0.235. Fails the rule; average
  price retained. See [results](ELECTRICITY_PREDICTOR.md).

- [x] **31. GDP Kalman candidate integration and uncertainty promotion — closed; production kept.**
  Item #21 finds recent gains from one factor and cautious GDP-mean blends but
  weaker shock behavior and no consistent interval improvement. Refit the full
  current bridge/factor/Kalman/HF ensemble on matching vintage/cadence inputs;
  evaluate prospective or untouched periods, early-quarter and actual daily
  target coverage, with compatible weights rather than stale component points.
  Compare robust calibration windows and parameter/revision uncertainty using
  released errors for the exact headline policy. Require coverage, width,
  interval-score and separate probability evidence before promotion; coordinate
  with #24/#26. Do not revert target-quarter corrections to recover old scores.
  September 30: pre-registered headline screen on item 21's 84 dates, candidate
  replacing the replayed Kalman forecast. One-factor headline MAE is worse over all
  quarters (14 days 2.624 vs 2.581; 45 days 2.506 vs 2.496) though better excluding
  2020 and since 2023. Rule fails; production Kalman kept. See
  [results](GDP_KALMAN_VALIDATION.md).

- [x] **32. Claims recursive stability and prospective baseline promotion — promoted.**
  Item #22 finds good recent two-year rolling accuracy but catastrophic positive
  extrapolations during the shock (14.82 trillion claims in one 28-day forecast).
  Successful finite OLS output is not an admissibility check. Compare causal
  stability constraints, regularization, direct-horizon forecasts and baseline
  fallback; evaluate positivity for both intermediate recursion and uncertainty,
  rather than silently trimming bad forecasts from scoring. Last-known/four-week
  baselines outperform fitted models on broad samples; validate unchanged policies
  on production-cadence/observed receipt grids before replacing reported values.
  Calibrate each horizon separately and test probabilities separately from bands.
  Financial predictors lose on matched training weeks; do not wire them without
  supported gains and complete source/freshness contracts. Coordinate with #23/#24.
  September 27: pre-registered screen of seven policies on the 2,436-date grid.
  A log-scale Huber fit of the same core features passes the dev (2015–22) and
  2023+ holdout gates: holdout MAE 9.3K/12.6K at 1/28 days vs production
  19.5K/56.4K, 28-day bias +5K vs +56K, all fits stable. Production's recent bias
  is 2020 leverage in level OLS, not recursive explosion (guards never fire outside
  2020). Probabilities beat production but not climatology in the six-event holdout.
  Promoted on user approval: log/Huber point under `claims_log_huber_v1` and
  matching released-error bands/probabilities (the in-sample log bootstrap covers
  only 83%/73%). Observed-error follow-through is #34. See [results](CLAIMS_STABILITY.md).

- [x] **33. Staged legacy vintage-cache refresh and scorecard rebuild — done locally.**
  Item #23 found 25 archives without retrieval receipts. Refresh in isolated
  paths using the shared bounded/paginated client, compare first-release coverage
  and missing events against the saved originals, then replace validated caches.
  Rebuild affected GDP/labor/Fed evidence on identical forecast dates and report
  denominator/label changes separately from model gains. Preserve original
  snapshots and never certify old caches from their current bytes alone.
  Coordinate with #14/#24; verification is not a freshness guarantee.
  September 29: 25 archives staged and compared on compacted change events; 24
  replaced (12 identical, 11 originals missing mostly missing-value events,
  DFEDTARU originally mis-dated to 2012), BBB spread kept (FRED's three-year ICE
  window has dropped history the original holds). No first-release label changed.
  Claims chain and Fed evidence rebuilt on identical dates: #32 verdict unchanged,
  claims seed 1,209/1,213 rows identical, Fed metrics move ≤1 meeting. CI's cached
  copies still need the same staged refresh. See [details](VINTAGE_REFRESH.md).

- [ ] **34. Full daily calibration replay and observed-error promotion.**
  Item #24 adds versioned evidence and automatic shadow ingestion, but the
  2019–August 2026 weekday grid has only 103 GDP, 259 payroll/unemployment each,
  and 408 claims saved matching predictions out of 2,000 slots per target.
  Recompute missing daily current-target forecasts with dated model/calibrator
  states and release-aware event ordering; retain missingness where inputs or
  historical state cannot be established. Capture real publication timestamps
  before validating same-day release/claims-target rollover. Accumulate genuine
  observed errors after deployment and test any cross-refit compatibility/pooling
  policy before feeding the shadow ledger into live calibrators. Compare point,
  interval and probability metrics separately on matching untouched dates and
  stress periods. GDP released-history reconstruction has only 72.3% overall
  and 22.2% 2020 interval coverage, so do not promote it. Coordinate #14/#24/#33.

- [x] **35. Government bridge shock robustness and stronger fiscal evidence — evaluated; not promoted.**
  Item #25 finds 2020 primary-government MAE of 16.445 pp versus 2.691 for a
  four-quarter mean, including +27.929% forecast growth against −4.467% first
  release. Diagnose employment/fiscal feature extrapolations and test robust
  fits, bounded baselines or causal gates on untouched quarters and full headline
  point/interval/probability metrics. The existing backup has only one genuinely
  missing-input quarter; three dates are not three independent events. Assess
  archival public construction, government employment detail or monthly fiscal
  outlays with explicit release timing and correct real-GDP mapping, retaining
  native frequency and missing events. Do not promote a simple baseline from
  this development screen alone. Coordinate #25/#33/#34 and retain no-promotion
  status until stronger evidence exists.
  September 30: the +27.9% forecast is +16.8 pp from carried CARES-era federal
  expenditure (transfers, inside a fit that includes 2020-Q2) and +9.8 pp from an
  out-of-range employment rebound. A pre-registered range gate leaves all in-range
  dates unchanged and cuts government MAE on the 19 out-of-range dates 24.6→3.2 pp,
  but headline MAE rises 2.568→2.630 because the overshoot offset other components'
  2020 under-forecast. Rule fails; production unchanged. New fiscal sources not
  pursued (no vintaged archive). See [details](GDP_GOVERNMENT_VALIDATION.md).

## Inflation audit additions — 2026-09-17

Recommended inflation order: **36 → 37 → 42 → 39 → 38 → 28 → 40 → 41 → 30**
(done: 36, 37, 38, 39, 28, 43; remaining: **42 → 40 → 41 → 30**, then #44).
Correct definitions/accounting before accuracy tuning. See
[inflation audit and reproducible evidence](INFLATION_STRUCTURE_AUDIT.md).

- [x] **36. Correct core CPI aggregation — implemented and tested locally.**
  Core points/samples now exclude food and energy. Rebuilt 258 matched research
  forecasts and 210 compatible calibration errors; legacy core errors are rejected
  and existing bundles migrate core calibration without replacing headline fits.
  Definition stamps follow forecasts and recaps. Saved September 17 core changes
  2.577% → 2.561%; Fed meter remains 77.7/hike. No deployment. See
  [results, migration and limitations](INFLATION_CORE_DEFINITION.md).

- [x] **37. Inflation basket audit and reconciled candidate — tested locally.**
  Verified source identities and December 2024 weights; built a separate 16-item
  candidate with disjoint categories and independent goods/services residuals.
  Tested 184 reconstruction months and 258 matched forecast rows. Recent one-month
  headline/core MAE worsens 0.302/0.113 → 0.335/0.137 pp; no promotion. Baseline
  zero core reconstruction error is a constructed identity, not independent skill.
  Research calibration is isolated and guarded. See [results and remaining
  approximation](INFLATION_BASKET_RECONCILIATION.md). Index-consistent aggregation
  and live integration are #42; the default basket still requires replacement.

- [x] **38. Separate live inflation training from frozen evaluation — implemented and tested locally.**
  Monthly refits still use December 2022. Compare expanding, rolling and frozen
  fits with matching available data, per-item/headline/core and stress metrics.
  Record actual training bounds and model versions; rebuild compatible calibration
  only after definition/accounting repairs. Do not assume newer fitting wins.
  Live/evaluation policy controls now support frozen, expanding and rolling fits;
  item receipts record actual bounds, data/implementation hashes and model versions.
  Tested four policies on 258 matched forecast rows each, with item and shock metrics.
  **Retain frozen December 2022:** expanding headline 1m MAE improves 0.306 → 0.299,
  but core worsens 0.115 → 0.119; rolling windows worsen core more. Rebuilt isolated
  policy-tagged research errors and guarded production calibration writes. Final
  basket/cadence calibration promotion remains #42/#28/#40. No deployment. See
  [results and policy contracts](INFLATION_TRAINING_POLICY.md).

- [x] **39. Inflation calendar alignment and release-relative target paths — implemented locally.**
  Replace positional/drop-missing lag semantics with explicit calendar features.
  Resolve daily AR terms from the required month, including recursive paths when
  the last CPI release is two months behind the current target. Distinguish current
  month from next unpublished release; test both sides of release day, ragged item
  histories, missing months, and per-feature provenance. Coordinate #28/#34.
  Calendar lags and dated item paths now bridge unpublished months; release-time
  masking distinguishes current-month and next-unpublished targets. Three CPI
  calendars are consolidated and corrected; provenance follows saved paths/history.
  Paired 258-row replay: recent one-month headline MAE 0.302 → 0.299 pp, core
  0.113 → 0.119 pp (mixed accuracy, timing correction). No deployment or #42
  promotion. See [implementation and evidence](INFLATION_CALENDAR_ALIGNMENT.md).

- [x] **40. Inflation joint bootstrap and recursive horizon uncertainty — evaluated; not promoted.**
  Shared RNG calls currently draw independent indices, despite correlated-bootstrap
  comments. Align residual dates, sample joint vectors, and propagate recursive
  forecast paths; retain explicit treatment of short histories and missing items.
  Compare calibrated daily, monthly, item and fallback intervals separately with
  coverage/width/interval-score and probability gates. Coordinate #28/#34.
  Since #39 the release-relative horizon is no longer clamped: when a CPI release
  slips to horizon 4 the calibrators (h=1–3) do not apply and the report falls back
  to this bootstrap interval (~0.6pp wide on stale 2026-09-27 local data vs ~1.9pp
  calibrated at h=3). Decide a tested h>3 policy as part of this item.
  September 28: pre-registered replay on item 28's panels. Joint month sampling
  narrows headline bands (overlapping-basket items offset, e.g. other_services vs
  mv_insurance −0.91) and cuts 90% coverage from 73–79% to 62–64%; horizon
  propagation is neutral and rarely exercised (124/136 rows one step). Independent
  draws kept; comments corrected; item bands seeded. Horizon 4+ now uses horizon-3
  released errors with a warning (user decision). See [results](INFLATION_JOINT_BOOTSTRAP.md).

- [x] **41. Inflation feature, residual-tail and basket-coverage contracts — implemented locally.**
  Make absent trained predictors and missing item weights visible; align point and
  sample missingness policies. Recompute missing derived residual tails rather than
  skipping a column with any historical value. Add bounded source-date-aware carries,
  diagnostics and failure tests before silently changing a fitted specification.
  September 29: residual items always rebuilt; omitted predictors recorded and
  warned; exogenous carries capped at 3 months with ages in provenance (never
  binding on item 28's as-of panel); points and draws share one item set, and an
  item with unusable inputs is held at its own last rate rather than dropped.
  Paired dry run changes headline by −0.007 pp. See [details](INFLATION_MISSING_DATA.md).


- [x] **42. Publication-dated CPI weights and index-consistent basket promotion — evaluated; not promoted.**
  Item #37 reconciles taxonomy but a fixed-weight YoY average still misses the
  published index. Compare explicit price-updated relative-importance/index-level
  aggregation and residual indexes, respecting weight publication dates and annual
  updates; do not claim historical-vintage evidence using December 2024 weights
  before publication. Align new parent indexes and existing series to matching
  retrieval/release vintages to separate revision effects from weighting error.
  Require positive, identified residual levels and out-of-sample reconstruction
  checks; never fit away errors with an unexplained remainder. Then evaluate the
  16-item basket under actual production cadence, version both headline/core
  calibrators and models, update report/Fed mappings, and verify point, interval
  and probability behavior before replacing the overlapping default basket.
  Prioritize before inflation model tuning; coordinate #28/#38/#39/#40.

  **Local research progress:** Publication-dated 2013–2026 weight catalog, index-mass
  residuals, annual chain links and matched-retrieval SA/NSA reconstruction are
  implemented and tested. Recent adjusted reconstruction MAE falls from
  0.143 → 0.031 pp headline and 0.076 → 0.010 pp core. On 258 paired monthly
  forecast rows, recent one-month MAE improves from 0.328 → 0.296 headline and
  0.131 → 0.097 core versus the refreshed legacy basket. **Not promoted:**
  2020–2021 accuracy worsens, headline bootstrap coverage remains too low, and
  production-cadence/vintage/calibration gates remain outstanding. Keep #42 open;
  #39 is complete, so retest promotion on the aligned calendar. Evidence and reproduction:
  [INFLATION_INDEX_BASKET.md](INFLATION_INDEX_BASKET.md).

  **September 28 production-conditions gate (pre-registered): fails every
  requirement.** Real-time vintages, 15th cadence, frozen policy, first releases:
  production-policy MAE 0.229 vs 0.228 headline, 0.130 vs 0.124 core; expanding
  2020–21 headline 0.330 vs 0.177. The revised-data recent gain largely disappears.
  Likely cause: chained history starts 2013-12 (108 vs 167 training months).
  Default basket retained; follow-up is #45.


- [x] **43. Official inflation release-calendar refresh and coverage checks — implemented locally.**
  #39 consolidated and verified CPI dates, but the schedule is still a checked
  snapshot and its coverage ends in December 2026 releases. Automate official
  BLS/BEA calendar ingestion with source receipts, timezone-aware publication
  times, change detection and expired/missing-coverage alerts. Audit the separate
  hard-coded PCE calendar before relying on it; never extrapolate unverified dates.

  Daily source-specific refresh, validated retained state, source/change receipts,
  coverage/age/failure warnings and workflow persistence are implemented. BEA PCE
  dates are corrected and fetched successfully; BLS returned HTTP 403 locally,
  so the verified CPI seed is retained with an explicit warning and daily retries.
  See [implementation and evidence](INFLATION_CALENDAR_REFRESH.md). No deployment.

- [ ] **44. Inflation release-causal promotion path: daily vintages, weekday grid and live receipts.**
  Item #28's screen is release-causal but monthly-cadence only, cannot fit the
  isotonic layer at production cadence, and rests on a single development panel.
  Archive intra-month daily predictor vintages (oil, gasoline, natural gas, jet
  fuel, breakevens, claims) and replay the production weekday current-target grid,
  including the daily-refresh items (energy, airfares, transport services) and an
  as-of Manheim source or an explicit production-equivalent fallback. Adopt the
  vintage/calendar refresh in CI with receipts, since the archive is currently
  gitignored local state. Revisit the isotonic activation threshold and the
  cross-refit compatibility/pooling rule as explicit tested policies rather than
  assumptions, and require both-events-and-nonevents windows before any near-zero
  probability is considered. Accumulate genuine observed receipts under #24 and
  validate unchanged candidate policies on untouched, cadence-matched dates
  before promoting probabilities or intervals. Coordinate with #23/#33/#34 and
  keep point, interval and probability metrics separate.

- [ ] **45. Extend CPI weight catalog to 2010–2012 and retest the index basket.**
  #42's candidate trains on 35% fewer months than legacy because publication-dated
  weights start with the 2013 release. Validate the 2010–2012 relative-importance
  detail (including the corrected 2012 release) against BLS sources, extend the
  chained history, and rerun `index_basket_release_causal` unchanged. Do not
  retune the gate; if the shock regression persists, retire the candidate.

- [x] **46. Manheim used-vehicle scraper data quality — fixed and backfilled.**
  The tracked `data/external/manheim_monthly_appends.csv` has no January–April
  2026 rows and repeats index levels across months (209.2 for May/July/August,
  213.4 for mid-May/mid-August/mid-September), suggesting the scraper re-reads the
  same figures. Verify against Cox Automotive's published values, fix the parser,
  add a repeated-value guard to `manheim.yml`, and backfill only verified months.
  Used vehicles now falls back to its last CPI rate when Manheim is too stale (#41).
  September 29: cause confirmed. Every article page is genuine, but its SEO
  description in the page head was copied between articles (May/July/August say
  209.2, the mid-January value; mid-month pages say 213.4, mid-March), and the
  regex took the first match. The parser now reads only the article body (failing
  closed without it), unescapes `&nbsp;` and accepts "was" phrasing. It matches the
  xlsx for October–December 2025 (202.9/205.4/205.5 vs 202.88/205.43/205.54).
  `--backfill` re-scraped January–September 2026 (all 17 published articles).
  Corrected full-month values: May 212.6 (was 209.2), July 210.0 (209.2), August
  208.2 (209.2); January–April and June added. Manheim YoY for July/August moves
  2.50→1.27 / 3.24→0.37; used-vehicle forecasts fall ~0.4/1.0 pp (headline about
  −0.01/−0.03 pp). Fetcher paths now resolve at call time, and a test guard fails
  any test that writes the tracked file (an earlier test briefly did; restored).

- [x] **47. Port and validate the retired unemployment move/ΔUNRATE models — evaluated; not promoted.**
  Ported `UnemploymentMoveModel` (P down/flat/up of the published 0.1 pp change) and
  the ΔUNRATE ridge from retired labor commit 6443f26 with calendar-month features;
  fixed the retired inference misalignment (Δ(M−2) live vs Δ(M−1) trained), silent
  previous-month claims reuse and NaN-as-flat labels. Release-causal replay on every
  weekday emission (1,486 rows / 85 months, 2019–Aug 2026) and the 28/14/7/1 grid:
  move Brier 0.645 vs climatology 0.639 (+0.007 [−0.032, +0.043]), Markov lag-1
  0.648; since 2023 and recent 24 months no gain on Brier or log score. Delta MAE
  0.103 vs no-change 0.098 since 2023. Both beat the biased production bridge except
  in 2020–21 stress. The retired +8.7% skill reproduces only with revised data and
  full-month (future-week) claims. No shadow field; `model_health`/`health_check`
  not ported (covered by operational monitoring). See
  [results](LABOR_UNEMPLOYMENT_MOVE.md); follow-through on production bias is #29.

- [x] **48. Legacy fed-inflation-forecast challengers after the port — evaluated; one proposed.**
  The retired repo kept changing models after the June 11 port (`c946dba`, `ddbbdbe`,
  shadow candidates). Inventoried all 26 post-port changes: 12 genuine model
  candidates, the rest already superseded (#39 calendar, archive/scorecards, freshness,
  #37/#42 basket accounting) or not candidates. Pre-registered gate on item 28's
  release-causal replay (production frozen, expanding, plus a 2016 expanding panel for
  power). **Only other_services → AR(1) clears:** item MAE −16% production / −7%
  expanding (DM p 0.027, 8/11 years); headline −0.006/−0.004 pp, core −0.002 pp. It is
  proposed, but the spec change is **not committed** because the calibration gate
  cannot run (#49); the exact diff is in the doc. Legacy headline claims do not replicate:
  food_home PPI +16% → +3% under the frozen policy, energy month-last and TSA airfares
  lose, and both mv_insurance specs improve the item but worsen headline/core. Tooling
  not ported. See [results](INFLATION_LEGACY_CHALLENGERS.md).
  **Follow-up:** the five `ddbbdbe` service simplifications as a bundle cut production
  headline MAE 0.231 → 0.217 (p 0.03) and core 0.130 → 0.123, but the bundle was
  not pre-registered. Medical (7/11 years) and food_away (6/11) individually miss the
  stability rule. Pre-register a bundle-level gate and retest it, ideally once #44's
  daily-path vintages exist, since ICSA-mapped items refresh intra-day.

- [ ] **49. Inflation calibration gate cannot run since #36.**
  `calibration_validation.py` fails with `Mismatched calibration forecasts` on every
  revision (verified on `72243a0` with inputs identical to main). Core errors now load
  from `inflation_core_v2/walkforward_results.csv`, while the gate's reference table is
  the legacy untagged `walkforward_results.csv`; forecasts differ by up to 1.9 pp on
  shared keys. Rebuild a definition-tagged reference store, or pair each series with its
  own store, then re-run the gate. It is a prerequisite for promoting #48's other_services
  change. Note that the gate reads stored errors only, so it does not test a spec change;
  a promotion also needs rebuilt, policy-matched error stores.

- [x] **50. Unemployment forecast bias — root cause found; causal shrinkage promoted.**
  The levels bridge u_t = a + b·u_{t−1} + Σc·x_t (b≈0.76–0.88) mean-reverts toward
  the 2002-to-date average rate; drifting level predictors no longer offset it,
  so production ran +0.23 pp high since 2023 (+0.33 recent 24 months) and put
  85–98% on "up". Pre-registered gate on the release-causal weekday-emission replay
  (1,951 rows / 91 months): the differenced bridge (root-cause fix) has the best
  recent accuracy but fails the 2020–21 probability check (+0.030 Brier vs +0.02 limit);
  rolling bias correction fails the no-change floor; no change fails stress
  probabilities. Causal shrinkage L + w·(bridge − L) passes every check: since-2023
  MAE 0.251→0.119 [−0.194, −0.071], recent-24 0.329→0.119, stress 1.225→1.111;
  90% interval score 1.75→0.59; threshold Brier 0.104→0.030. Wired so point, band
  and probabilities share the adjusted forecast; its calibrator uses C's own 123
  released errors, stored under `src/labor/config/` because CI's cache restore
  would overwrite `data/processed`. November line: 4.29% [3.88, 4.46] → 4.11%
  [3.89, 4.31]. State refreshes monthly in `refit.yml` via
  `--refresh-production` (gate rerun; state rewritten only if C still wins; #34 for
  live receipts). See [results](LABOR_UNEMPLOYMENT_BIAS.md).

- [x] **51. GDP email: full headline attribution (factor/Kalman news by series → component); numbers phase.**
  **Closed by design (2026-11-15).** The GDP card's Layout A puts the weekly-data
  nowcast beside the forecast. Its rows are linear and sum exactly to the nowcast, so
  they explain the nowcast with no factor/Kalman tracing; the forecast tile keeps its
  blend line ("blends bridge n% · factor n% · Kalman n%"). Component attribution of
  the blend is no longer needed. See [GDP nowcast](GDP_NOWCAST.md).
  Original item: follow-up to the GDP card's "Where Qn growth comes from" components
  section. Trace factor/Kalman news by series into each component for full headline
  attribution, then do the numbers phase. Day-to-day state is
  `data/processed/gdp_attribution_state.json`.

- [ ] **52. Automatic release-calendar coverage for every model input.**
  Only CPI/PCE have an automated official-calendar refresh (#43), and BLS still
  returns 403, so CPI runs on a verified seed. FOMC decision days are hard-coded
  in `fed/monitor.py` (verified 2026-09-07), and fall back to "FOMC calendar needs
  updating" when they run out. GDP and labor have no release calendar at all.
  Extend #43's machinery to every release the models and email use: BEA GDP and
  PCE, the BLS jobs report and CPI, DOL weekly claims, Census retail sales,
  durables/core capex, advance trade and housing starts, and FOMC meetings.
  For each, keep source receipts, timezone-aware publication times, change
  detection and an alert when coverage drops below a set horizon (e.g. 60 days).
  Never extrapolate unverified dates. Then use the calendar for an "upcoming
  releases" line in the email, release-day freshness checks (an expected release
  that didn't arrive is a warning) and #34's publication timestamps.
  *Progress 2026-11-14:* `src/shared/release_calendar/` now refreshes BLS (PPI,
  jobs report, JOLTS), BEA (incl. next-year page), Census, Fed G.17 and FOMC daily
  with receipts, last-good retention and a 14-day coverage warning; the Fed monitor
  reads FOMC days from it; the email has a "This week's releases" block. Still open:
  DOL claims schedule, release-day freshness checks and #34's timestamps.

- [ ] **53. Recession monitor, built like the Fed decision monitor.**
  Add a recession-probability card that works like `src/fed/` (data → model →
  backtest/evaluate → monitor → render), with its own email card and signal.
  Candidates to evaluate release-causally against NBER peaks and troughs: a
  Sahm-rule real-time trigger (from the unemployment nowcast), yield-curve probit
  (10y–3m), credit spreads and financial conditions, claims momentum, and the GDP
  card's P(GDP < 0) with the component bridge. Combine into a 6–12-month
  probability with a live breakdown by driver. Validate on vintage data: few
  recessions means wide uncertainty, so report Brier/log score with intervals and
  avoid overfitting to 2001/2008/2020. Design first, the same way as the GDP email
  section.

- [ ] **54. GDP nowcast: revisit TSA checkpoint throughput about 2027Q1.**
  TSA is archived daily (`data/processed/gdp_nowcast/series/tsa.csv` plus raw
  snapshots) but disabled in `gdp_nowcast.yaml` (`tsa_throughput`, `enabled: false`).
  At design time it had 19 usable quarters since 2022Q1 (y/y against a 2019 baseline),
  and outside COVID it tracked air transport (quarterly correlation 0.52) rather than
  consumer services (0.18). In the out-of-sample services
  bridge it moved MAE 0.890 → 0.883 (90% CI [−0.05, +0.04]), and its coefficient
  flipped sign in 2024Q4. Once there are 16+ clean y/y quarters (about 2027Q1), score
  it with the same pre-registered gate (add `tsa_archive` to the replay's gated
  groups and run its counterfactual) and enable it only if it passes.

- [ ] **55. GDP nowcast: DTS near release only? (owner decision).**
  The pre-registered gate dropped the Daily Treasury Statement (government row MAE
  2.00 → 2.08 overall; −6.3% at 46_75d, −9.0% over 75 days). But it helped close to
  the release: +5.9% at 1_7d and +6.0% at 8_21d (Task 13b). A rule that uses DTS
  only within ~21 days of the advance release was not pre-registered, so adopting it
  is the owner's call. If adopted, it needs its own pre-registered, release-causal
  test, not a re-read of the same backtest.
