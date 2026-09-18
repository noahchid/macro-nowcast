# Inflation audit — September 17, 2026

Historical audit of the deployed source at the time. **#36 is now corrected
locally**; see [implementation and evidence](INFLATION_CORE_DEFINITION.md).
Item #37 now has a tested research candidate; its promotion and remaining index
aggregation issue are #42. See [basket results](INFLATION_BASKET_RECONCILIATION.md).
The other findings remain open.

Offline audit of the then-deployed source. Findings below are not accuracy estimates;
no inflation model, calibration store, or production configuration was changed.
Reproduce the numeric examples with
`PYTHONPATH=src .venv/bin/python -m inflation.backtest.structure_audit`.
The saved JSON records source hashes.

Recommended order within the inflation work: **#36, #37, #39, #38, #28, #40,
#41, then #30**. Correct the target and accounting before comparing models or
rebuilding calibration. Keep existing GDP/labor numbering stable.

| Item | Priority / effort | Evidence and acceptance criteria |
| --- | --- | --- |
| #36 Core definition | Critical / small code change, broader recalibration | `models/aggregator.py` excludes only the energy group in points and samples. Food remains in core. A synthetic basket with food at 10% and every other item at zero reports core 1.4941%, where exclusion gives zero. Correct every point/sample/interval consumer; regenerate compatible core calibration and inspect downstream Fed inputs before release. |
| #37 Component accounting and weight vintage | High / medium–large | `cpi_items.yaml` includes transportation services alongside airfares and motor insurance. `data/transforms.py` explicitly derives insurance from transportation less airfares, then the aggregator includes all three. Core-goods residual is computed before insurance and other-services residual; the latter then subtracts the newly computed goods residual. This order determines the allocation of an unidentified remainder. Audit a mutually exclusive basket, direct series/proxy identities, and residual reconciliation. Weights labeled December 2024 total 1.007 before normalization; normalization is supported but does not establish correct category coverage or historical weights. |
| #38 Production training policy | High / medium | `model_registry.get_train_end` returns configured December 2022; `monthly_update.fit_all_models` passes it unchanged. Refreshing data/refitting therefore does not expand the sample. Separate frozen evaluation and live training cutoffs; compare expanding/rolling/frozen policies on the same released data and document any stress loss. |
| #39 Calendar features and ragged targets | High / medium | `ItemModel.prepare_features` shifts rows, while `Forecaster` builds histories after dropping missing observations. Daily `_nowcast_daily_item` uses the latest actual for every AR term, independent of configured lag or target month. Before a new CPI release, latest actual can be two months behind the current-month target. Test pre/post-release paths, missing calendar months, explicit recursive intermediate months, and per-feature source dates. Current daily target is always the current month; clearly distinguish that from the next unpublished CPI month. |
| #28 Release-aware validation (existing) | High / large | `backtest/walk_forward.py` slices a current monthly frame by observation month, not publication timestamp/vintage. It refits each origin while live fitting remains frozen. Its Cleveland comparison uses a one-year expectations series against near-term monthly YoY targets. Build release-aligned first-release headline/core and per-item baselines, including persistence, before claiming improvements. Extend the existing item rather than create a duplicate. |
| #40 Joint uncertainty and horizon propagation | Medium–high / medium | `Forecaster` and daily engine pass one RNG successively to `bootstrap_samples`; each call draws new indices. Identical dated residual series produce correlation 0.0084 across 10,000 draws instead of 1. Residual dates are not aligned and monthly intervals add one-step residuals separately at each horizon rather than simulating recursive paths. Daily aggregate bands are normally overridden by OOS calibration, so this is primarily a monthly/item/fallback problem, not proof that every live band uses independent draws. Validate coverage, width, interval score and probabilities independently. |
| #41 Input and basket coverage contracts | Medium–high / medium | `prepare_features` silently skips entirely absent exogenous columns; aggregator points renormalize missing items while sample aggregation can propagate NaNs. `compute_all_residuals` skips an existing residual column when *any* value exists, so new missing tail values are not recomputed. Add explicit trained-feature requirements, bounded carries, basket coverage and missingness diagnostics, residual-tail recomputation, and matching point/sample policies. |

Core CPI is the index excluding **both food and energy**, per the
[BLS CPI FAQ](https://www.bls.gov/cpi/questions-and-answers.htm).
The taxonomy/proxy review must consult official series definitions before choosing
replacement series. This audit establishes internal inconsistencies, not a claim
that a particular replacement basket is already validated.

Existing #30 covers electricity price versus CPI-index predictors. Existing #34
covers daily replay and observed calibration evidence. Reuse those workstreams.
A model change must invalidate or version incompatible historical error stores;
relabeling the old core errors would not repair their target definition.
