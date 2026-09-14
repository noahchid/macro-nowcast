# GDP high-frequency training and partial-quarter validation (#17)

Implemented and evaluated locally. The shared HF fitter now uses each component's
exact complete training sample and an explicit missing-feature policy. A separate
causal research pipeline learns from dated out-of-sample bridge errors and compares
expanding-history, rolling-window and gated adjustments. **The causal candidates
are not promoted to the daily pipeline.** No production refit, source refresh,
email or deployment occurred.

## Training infrastructure

Previously, HF feature means and standard deviations were estimated before joining
them to each component's residuals. A short joint sample triggered repeated removal
of the last configured feature until a fit became possible. The fitted specification
therefore depended on feature-list order.

New fits require all explicitly mapped features and at least the configured number
of complete residual/feature observations. They standardize on exactly those joined
rows, separately for each component. Missing columns, insufficient complete rows,
and constant features disable the component with a recorded reason. A missing
trained feature at inference suppresses the entire component adjustment; remaining
coefficients are not silently treated as a replacement model.

State schema 2 stores component statistics, coefficients, the feature policy and fit
diagnostics. Legacy states remain readable with explicitly labeled legacy behavior.
The configuration-hash refit gate changes for this training policy. Merely decoding
an old model does not upgrade its statistics.

The existing quarterly production caller still supplies in-sample bridge residuals
and completed-quarter HF features. That provenance is now explicit in its serialized
fit diagnostics. Correct standardization does **not** make those residuals causal.
Replacing that caller requires the promotion work under #26.

## Dated research panel

The panel reuses cached ALFRED inputs from #12. For each reference date it fits the
bridge using only released, earlier-quarter targets and computes the forecast
without HF adjustment. It aggregates HF data available before the cutoff only,
truncated to the target quarter. Labels and release/fallback/missing status remain
separate columns; failed baselines are not replaced with zero.

The original 370-date grid covered only month 3 and post-quarter dates. The extended
grid adds eight weekly reference offsets in months 1–2 per quarter, producing:

- 706 forecast dates across 42 target quarters;
- 4,942 component rows, including 3,899 finite primary pre-release forecasts;
- 692 usable primary rows in month 1, 834 in month 2, 1,210 in month 3 and 1,163 after quarter-end;
- 163 missing baselines, concentrated in month 1 (149), retained explicitly.

`actual_first` means the initial value in the available ALFRED archive, not an
independently verified BEA publication archive. Real growth labels use current and
previous-quarter levels from the same initial target-release vintage. Direct
contribution series retain their native units. Initial archive release lags in this
panel are 25–84 days after quarter-end. The panel manifest preserves source hashes,
coverage, original-grid identity and the exact generated grid.

## Causal learner and gate

At each forecast date, a component learner may use only primary bridge errors from
earlier target quarters whose labels were released strictly before that date.
It chooses one complete historical example per quarter, from the same monthly
horizon and closest available elapsed day. It never uses the current quarter's
outcome or treats repeated weekly forecasts as independent training quarters.

The fixed development screen uses ridge alpha 5, a ±1.5 component-unit cap and a
minimum of 16 quarters. Expanding fits use all eligible quarters; rolling fits use
the latest 20. All released training quarters, including COVID, remain eligible.
Statistics are fitted on the exact selected rows; coefficients, means, standard
deviations, training quarters and latest label dates are saved for inspection.

The gate considers only already-released historical candidate forecasts from the
same component/horizon. It averages errors within economic quarters, requires at
least eight validation quarters, at least 5% lower MAE than the paired bridge, and
no worse mean squared error. Otherwise it applies no adjustment. Candidate skill
is conditional on fit availability; this implementation compares each candidate
with its paired baseline on those dates. It is not evidence from an independent
holdout or a universally shared candidate denominator.

## Results

Since 2023, using the same eligible primary forecasts for each component:

| Component | Dates | Baseline MAE | Expanding MAE | Rolling 20 MAE | Gated MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Consumption goods | 120 | 2.395 | 2.601 | 3.090 | 2.395 |
| Consumption services | 237 | 1.253 | 1.111 | 1.212 | 1.205 |
| Nonresidential investment | 240 | 4.411 | 4.411 | 4.411 | 4.411 |
| Residential investment | 239 | 5.800 | 5.951 | 5.884 | 5.800 |
| Net exports | 108 | 0.901 | 0.881 | 0.866 | 0.882 |

Growth components use annualized component-growth percentage points; net exports
uses GDP contribution points. These are **not headline GDP errors**. The report also
saves quarter-balanced metrics and separate horizon results. A candidate that cannot
fit defaults to its unchanged baseline, so coverage and fitted counts must accompany
its overall MAE.

Only 97 of the 3,899 evaluated component/date rows receive a gated adjustment. Goods
and residential adjustments fail the gate in the recent window. Nonresidential
investment never meets the minimum joint training history: its late-horizon sample
reaches only 11 released complete quarters, mainly limited by archived credit-spread
availability. No feature was dropped and no minimum was relaxed to force a fit.
Government and inventories have no mapped HF adjustment in the existing specification.

The results support further testing of services and net exports, not a blanket HF
promotion. The expanding services fit helps more than the rolling fit in this screen;
the gate is more cautious. No new residential scale or clipping threshold was tuned.

## Reproduce and limits

```sh
python -m gdp.backtest.hf_training_panel --extend-early-grid
python -m gdp.backtest.hf_causal_report
```

Artifacts live under `results/backtest/gdp_hf_causal/`: the panel, effective grid and
manifest, followed by `comparison/predictions.csv`, `summary.csv`,
`horizon_summary.csv` and `report.json`. The learner verifies its panel checksum and
rejects source/input changes during evaluation. No new data downloads are required.

These are reconstructed forecasts with per-date bridge refits, not archived live
emissions or exact production coefficient/cache history. Month buckets and nearest
elapsed days approximate horizon matching; post-quarter dates share one bucket.
Hyperparameters and specifications belong to a reused development sample. There is
no headline ensemble, interval, probability or deployment validation here. #26 records
prospective/cadence validation and production integration; #21/#24 remain relevant.

Validation: **779 tests passed**, with 14 existing dependency warnings. New tests
cover exact component statistics, feature-order invariance, missing-feature behavior,
state round-trips, same-vintage labels, partial-quarter inputs, early-grid generation,
future-label perturbations, unique-quarter gates and manifest integrity.
