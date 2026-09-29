# Inflation missing-data contracts — item 41

Four silent behaviours were confirmed in code and replaced with explicit,
tested contracts. None changes a forecast when inputs are complete.

| Behaviour before | Contract now |
|---|---|
| `compute_all_residuals` (legacy path) skipped any residual column that already had history, so an appended month or a revised source left a stale derived value. | Derived residual columns are always dropped and rebuilt from their sources (the partition path already did this). |
| A configured predictor absent from the data at fit time was silently dropped, so the fitted specification differed from config with no record. | `ItemModel.omitted_predictors` records it; the model summary and the daily report warn. The reduced fit is kept (no untested behaviour change). |
| Exogenous predictors were carried forward from their last observation with no age limit. | Carries are capped at `max_carry_months` (default 3, as in labor); provenance records `carry_months`, and older values are `stale` (missing). |
| A missing item was renormalized out of the point forecast, but its NaN draws made every headline/core draw NaN. | Points and draws use the same finite items. When an item's model inputs are unusable it is held at its own last observed rate (`persistence`, reason `model_inputs_missing`) instead of being dropped; basket coverage (weight share, missing items) is recorded on the result and signal, and any remaining gap is warned. |

## Evidence the cap does not bind historically

On item 28's 44 production-policy cadence dates (as-of vintages, 2023-01→2026-08),
the oldest carry any configured predictor needed was 3 months (electricity, once);
every other predictor was 0–1 months old. Manheim has no vintages and could not be
measured there.

## Paired dry run (identical cached data, refit + daily, dated 2026-06-15)

| | `main` | This change |
|---|---|---|
| Headline | 4.135% | 4.128% |
| Core | 2.901% | 2.892% |
| Used vehicles | built from a December 2025 Manheim value carried four months | held at its last observed rate (−2.0%), with a warning |

Before the persistence fallback, the cap made used vehicles drop out and the
basket renormalize (headline 4.297%), which implicitly assumed used vehicles
inflate at the basket average. That is why the fallback exists.

## Manheim data quality (not fixed here)

The tracked Manheim file has no January–April 2026 values, and the scraped index
levels repeat across months (209.2 for May, July and August; 213.4 for mid-May,
mid-August and mid-September), which suggests the scraper re-reads the same
figures. Production's current targets (September needs July; October needs
August) have values, so the cap does not bind today. Tracked as #46.
