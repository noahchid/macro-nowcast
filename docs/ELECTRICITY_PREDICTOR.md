# Electricity average price versus CPI electricity index — item 30

Production's energy model (v2, ridge) uses `electricity_price_yoy` at lag 0: the
YoY of BLS average price `APU000072610` (dollars per kWh). BLS recommends CPI
indexes, not average prices, for measuring change over time. The alternative is
the YoY of the seasonally adjusted CPI electricity index `CUSR0000SEHF01`. Both are
published with the CPI release, so the target month is never available when a
forecast is made; both are carried from their last release under the same rules.

## Pre-registered comparison (written 2026-09-29, before the replay ran)

Harness: item 28's release-causal replay (`release_causal_probability.run_panel`)
on both panels (`production_frozen` 2023-01→2026-08, `causal_expanding`
2019-01→2026-08), archived ALFRED vintages, 15th-of-month cadence, first-release
targets. The only difference between arms is the energy model's electricity
predictor (same lag 0, same ridge alpha grid, same other predictors). The CPI
electricity index vintages are archived first.

**Replace** the average-price predictor only if all hold:

1. Energy item MAE (against first-release energy CPI YoY) is lower on both panels.
2. Headline MAE is not higher on either panel.

Core is excluded by construction (energy is not in core) and is reported only as
a check that it is identical. Intervals and probabilities are not gated: the
change touches one 7%-weight item and the calibrated headline path is shared.

## Result (run 2026-09-29): keep the average price

`PYTHONPATH=src python -m inflation.backtest.electricity_predictor` (a few minutes;
outputs in `results/backtest/inflation_electricity_predictor/`). The index vintages
are archived at `data/processed/inflation_index_vintages/CUSR0000SEHF01.parquet`
(verified; ALFRED history from 2013-01, realtime end 2026-09-18).

| MAE, pp (paired rows) | Average price (current) | CPI index |
|---|---|---|
| Energy, production_frozen (43) | 1.493 | 1.507 |
| Energy, causal_expanding (91) | 1.754 | 1.712 |
| Headline, production_frozen | 0.2307 | 0.2349 |
| Headline, causal_expanding | 0.2004 | 0.1996 |
| Core, both panels | identical | identical |

The index improves energy on the longer expanding panel (−2.4%) but worsens it
under the production policy (+0.9%) and worsens production-policy headline, so
both requirements fail. Identical core confirms only the energy model changed.
BLS's guidance favours indexes for measuring price change, but at this horizon and
weight the choice makes no reliable forecasting difference; the average price stays.
