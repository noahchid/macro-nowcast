# Labor cadence experiment

Offline current-code replay, 2019–September 2026: 4,664 forecasts across 583 first-release outcomes, with paired cadence and every-cutoff policies on the existing 28/14/7/1-day release grid. No network calls or production writes.

The active daily workflow invokes the refit runner each weekday. Monthly labor fits occur when the completed-target fingerprint changes or the month changes, plus the explicit 15th workflow opportunity. Thursday additionally refits claims. Claims also refit during a monthly labor fit. Cold-start initialization occurs two months before the first forecast; failures can invoke the production-style claims self-heal. Coefficients are held between simulated refits, while inference uses freshly selected input vintages and the same current-calendar-month observed claims proxies as the daily engine.

All releases and observation dates strictly precede event dates. This excludes same-day releases even when the live workflow runs after the release. Target-matching flags therefore reflect the conservative simulated information set. Fixed release horizons can fall on weekends, and many monthly targets differ from the calendar-current month that production predicts. The parent comparison adds weekday/target-matching cohorts; the full grid is a counterfactual research panel, not an archive of emails. Manual runs, cache loss, historic code changes and within-day workflow ordering are not reconstructed.

Both policies have identical missing counts: 15 claims, two NFP, two unemployment. The monthly failures are missing lag1 targets around delayed late-2025 releases. The claims failures are beyond the model's supported six-step recursion. No October 2025 UNRATE observation exists in the cached history, so there is no fabricated October outcome. See missing_feature_diagnosis.json.

Intervals here are raw in-sample residual bootstrap distributions (2,000 draws, seed42), never old OOS calibration stores. Cadence-vs-every-cutoff since2023 h1 MAEs are 19,454.54 vs19,466.30 claims, 98.50 vs98.25 thousand payroll jobs, and0.25264 vs0.25249 unemployment percentage points. Corresponding cadence raw90 coverage is94.7%,84.1%,53.5%. Monthly h1 is mostly outside the actual production target policy; these numbers alone do not establish live calibration.

Input/source snapshots and SHA256 receipts are preserved under inputs and manifest.json. Existing source vintage caches discarded explicit missing observations during collection, so historical withdrawals cannot be fully reconstructed.
