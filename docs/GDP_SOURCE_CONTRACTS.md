# GDP source contracts and government fallback

The source-contract change gives existing data accurate names and preserves native frequency. It does not replace the underlying economic series.

| FRED series | Legacy cache alias | Canonical alias |
| --- | --- | --- |
| MNFCTRSMSA | `mfg_inventories` | `mfg_sales` |
| NEWORDER | `cap_goods_shipments` | `core_capital_goods_orders` |
| MANEMP | `ism_manufacturing` | `mfg_employment` |

`FGEXPND` remains `federal_expenditures`. It is quarterly current expenditure data, not the real government consumption/investment GDP target. Its bridge predictor uses nonannualized quarterly percent growth (`federal_expenditures_qoq`), repeated across the three reference-quarter months so the quarterly bridge mean retains that growth rate. This must not become an invented monthly growth sequence. Actual ALFRED release dates still gate vintage availability; any approximate release lag used elsewhere is not an official release calendar.

The government bridge retains at most one-quarter carry for fiscal data. The research candidate tests a separately fitted backup when that allowance cannot produce a finite input, using observed government-employment monthly growth and lagged government GDP growth. The candidate is not promoted to production after the unfavorable error evidence below. It does not invent a fiscal observation, permit unlimited carry, or read the forecast-quarter outcome. If the backup's own inputs are unavailable, the forecast stays missing.

Source identities were checked against FRED's [manufacturers sales](https://fred.stlouisfed.org/series/MNFCTRSMSA), [core capital-goods orders](https://fred.stlouisfed.org/series/NEWORDER), [manufacturing employment](https://fred.stlouisfed.org/series/MANEMP), and [federal current expenditures](https://fred.stlouisfed.org/series/FGEXPND) definitions. Actual inventory and shipment series are not added without a separate accuracy test.

Approximate replay withholds the complete fiscal reference quarter until quarter-end plus 120 days. This deliberately conservative modeling assumption can withhold data already released and often leaves the fiscal input beyond the one-quarter carry window; it is not a real-time scorecard. Use actual-vintage replay for performance assessment. Native quarterly transforms retain missing quarters and never manufacture monthly changes or fill an unavailable quarter.

## Bounded released-input comparison

Run `python -m gdp.backtest.source_contract_report`. The command reads the existing isolated GDP vintage cache and writes `results/backtests/gdp_source_contracts/`. It fits only the government bridge on the 12 cached 2025-Q4 reference dates, comparing the same new frequency contract with and without the backup. It does not refit the complete headline ensemble, factor model, Kalman model, or HF adjustment.

| Forecast date | Primary only | With backup | First-release actual | Backup error |
| --- | ---: | ---: | ---: | ---: |
| 2025-12-03 | Missing | 0.614% | −5.124% | +5.738 pp |
| 2025-12-10 | Missing | 0.614% | −5.124% | +5.738 pp |
| 2025-12-17 | Missing | 1.267% | −5.124% | +6.391 pp |

Government forecast coverage rises from 9/12 to 12/12. Predictions on the other nine dates are unchanged. The additional forecasts are inaccurate against the first release; this demonstrates availability recovery, not an accuracy improvement. The outcome is QoQ SAAR reconstructed from both GCEC1 real levels in the February 20, 2026 release vintage. All prediction inputs strictly precede their forecast dates. The experiment preserves input/source hashes and feature audits.

## Serialized model migration

Canonicalize both raw and derived cache aliases before transforms. Keep only one equivalent column so factor models do not count the same series twice; reject conflicting old/new values. Cached fiscal `mom` columns must be removed/rebuilt under the native-frequency contract rather than retained because they already exist.

Refit the complete GDP bundle after this contract change. Renaming a serialized bridge feature or editing a stored configuration is insufficient: factor/Kalman feature lists, fitted transforms, and fiscal coefficients also depend on the old contract. The quarterly refit gate's full configuration hash changes even when the GDP target vintage has not changed. Daily inference must reject an older bundle source-contract version before using canonical input columns. Continue to increment that version for future incompatible source/transform changes.

Focused tests exercise backup activation after allowed carry, preserved one-quarter carry, missing backup inputs, and the same-vintage first-release target calculation. No production data or serialized model was written by this experiment.

Item #25 retains government fallback and full-headline validation work. These changes are local; no production refit, email, deployment, or source-cache write occurred.

Validation on 2026-09-13: **736 tests passed**, with 14 existing dependency deprecation warnings. GDP-focused validation covers alias/value preservation, conflicting cache columns, refit gating, native quarterly transforms, release-day boundaries, missing quarters, cache revisions and shared/standalone fetch parity.

Final review also fixed alternate-config replay to honor caller-specified quarterly source frequencies and release lags. All 14 trajectory/frequency tests pass after that change.
