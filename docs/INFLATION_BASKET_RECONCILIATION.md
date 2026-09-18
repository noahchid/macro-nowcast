# Inflation basket reconciliation — #37

Audited and tested locally on September 17, 2026. A **16-component research
candidate** now has explicit, non-overlapping categories and independently anchored
residuals. **The default basket and production calibration remain unchanged.**
The first candidate worsens most paired forecast metrics; index-consistent weights
and production integration are follow-up #42, not a promotion from this screen.

## Source findings and corrected candidate

The claimed December 2024 weights did not match the
[BLS CPI-U table](https://www.bls.gov/cpi/tables/relative-importance/2024.htm).
The candidate uses that exact table as a frozen research cross-section, not as
current 2026 weights or weights available at every historical forecast date.
`weight_source.json` preserves the selected published rows and residual arithmetic.

| Previous basket | Candidate |
| --- | --- |
| Transportation total plus airfares plus synthetic insurance | Airfares plus transportation excluding airfares; insurance stays within the latter. Transportation less airfares cannot identify insurance alone. |
| Education & communication label for `CUSR0000SAE1` | Tuition, school fees and childcare, `CUSR0000SEEB`, with its own service-category weight. The old index includes education goods and does not cover communication. |
| Recreation services label for `CUSR0000SERF01` | Accurate club membership/sports fees label and weight; remaining recreation services belong in the residual. |
| All-apparel weight applied to men's/boys' index | Full apparel series `CPIAPPSL` and matching apparel weight. |
| Goods/services residuals allocated in calculation order from core CPI | Goods residual from `CUSR0000SACL1E`; services residual from `CUSR0000SASLE`, independently subtracting observed shelter and transportation totals and named service leaves. |

Official series definitions:
[FRED education](https://fred.stlouisfed.org/series/CUSR0000SAE1),
[tuition and childcare](https://fred.stlouisfed.org/series/CUSR0000SEEB),
[club and sports fees](https://fred.stlouisfed.org/series/CUSR0000SERF01),
[apparel](https://fred.stlouisfed.org/series/CPIAPPSL),
[core goods](https://fred.stlouisfed.org/series/CUSR0000SACL1E),
[nonenergy services](https://fred.stlouisfed.org/series/CUSR0000SASLE).
Four new monthly series were fetched into isolated research files; existing
production columns and their observation window were reused without replacement.
The retrieval receipt records titles, adjustment, frequency, timestamps and checksum.

The candidate's goods/services parent shares are **19.388% / 60.705%**. Along with
food at home **8.043%**, food away **5.648%** and energy **6.216%**, they sum to 100%.
The published rounded core total is 80.094%; its two parent shares sum to 80.093%.
The candidate retains those parent shares and records the rounding discrepancy.

## Accounting implementation

`cpi_items_reconciled.yaml` is a separate research configuration. The generic
partition routine checks weight identities, unique leaf coverage, positive weights,
cycles, unknown children, unreachable nodes and duplicate direct series. Each
residual uses an explicit observed parent and named siblings; nested categories
use their observed parent series rather than another calculated residual.

All residual rows are recomputed, including incomplete tails and previously cached
synthetic values. Missing required input values propagate as missing, rather than
being replaced with zero or an old synthetic target. Tests verify calculation-order
invariance and transport/goods/services identities. The legacy default dispatch is
unchanged.

Correct hierarchy does **not** make fixed-weight averages of YoY rates an exact CPI
index formula. BLS relative importance changes as relative prices and expenditure
weights change; seasonal adjustment and source vintages also matter. That remaining
aggregation approximation is explicit rather than absorbed into a core-derived
residual.

## Reconstruction before forecast scoring

There are **184 common complete months**; the recent window has **40 months**.
Reconstruction below uses observed component values, not forecasts:

| Window / target | Baseline MAE | Candidate MAE |
| --- | ---: | ---: |
| All / headline | 0.097 | 0.162 |
| All / core | approximately 0 | 0.041 |
| Since 2023 / headline | 0.055 | 0.151 |
| Since 2023 / core | approximately 0 | 0.082 |

All values are percentage points. **Baseline core reconstruction is tautological**:
its synthetic residuals are backed out of the very core index used as the benchmark.
It is not an independent accuracy success. Candidate headline and core are assessed
against independent published aggregate columns. Candidate partition identities are
also constructed identities and are tested for arithmetic, not counted as accuracy.

Recent candidate headline forecast bias is +0.139 pp, versus +0.143 pp in observed
basket reconstruction. Core has +0.061 pp forecast bias versus +0.070 pp reconstruction
bias. This suggests the remaining aggregation/source alignment deserves attention
before predictor tuning. It does not isolate fixed weights from source revisions:
the new anchors were retrieved later than the reused common data.

## Paired forecast results

Replayed **258 identical origin/target/horizon rows**, using the #36 corrected-core
baseline, unchanged predictor specifications where applicable, and the same draw
count/seed. No targets or dates were dropped to make the candidate look better.

| Since 2023, 40 rows per horizon | Headline MAE, baseline → candidate | Core MAE, baseline → candidate |
| --- | --- | --- |
| 1 month | 0.302 → 0.335 | 0.113 → 0.137 |
| 2 months | 0.504 → 0.511 | 0.192 → 0.197 |
| 3 months | 0.663 → 0.665 | 0.282 → 0.258 |

All-period one-month MAE also worsens: headline **0.328 → 0.353**, core
**0.179 → 0.211**. During 2020–2021, one-month core MAE rises **0.306 → 0.370**.
Recent nominal 90% bootstrap coverage drops from **67.5% to 52.5%** for one-month
headline and **97.5% to 82.5%** for core. These are bootstrap diagnostics, not the
live calibrated report bands. Saved outputs also include width and interval score.

Both headline/core research error stores were rebuilt separately for each basket
(210 errors each after the existing COVID exclusion). They are not live calibrators.
Forecast rows carry `basket_version`; the production backtest writer rejects research
baskets before writing, and production error loading excludes candidate-tagged rows.
This prevents accidentally importing the candidate solely because it shares #36's
food-and-energy exclusion definition.

## Reproduction and limits

```sh
# Optional explicit refresh of only the four research reference series:
PYTHONPATH=src .venv/bin/python -m inflation.backtest.basket_inputs
# Cached replay; does not change production data, model files or calibration:
PYTHONPATH=src .venv/bin/python -m inflation.backtest.basket_validation
PYTHONPATH=src .venv/bin/python -m pytest tests/inflation/test_partitions.py -q
```

Artifacts live in `results/backtest/inflation_basket_v1/`. Report hashes bind the
cached macro input, supplemental retrieval, configurations and forecasting source.
This uses revised inputs, frozen 2024 weights even before their publication, and
expanding-origin refits rather than the frozen live cutoff. It is development
research, not release-vintage or untouched holdout evidence. Rebuilt error stores
are definition-compatible with the candidate but have not established prospective
interval/probability skill. No email, deployment or production refit occurred.

Validation: **865 tests passed**, with 29 existing warnings. Twelve new cases cover
partition identities, order independence, stale derived tails, missing anchors,
invalid hierarchies, correct source mappings, unchanged default configuration and
research-basket calibration isolation.
