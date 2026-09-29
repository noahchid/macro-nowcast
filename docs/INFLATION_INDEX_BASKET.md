# Publication-dated CPI index basket — TODO #42

The research implementation improves recent point accuracy, but is **not promoted**.
The shock-period regression and weak headline interval coverage fail the promotion
case. Item #42 remains open for production-cadence/vintage and uncertainty gates;
#39, #38, #28 and #40 supply those prerequisites. No live model, calibration store,
report, Fed input, or deployment changed.

## Implementation and source policy

`inflation.backtest.index_basket_validation` builds a catalog from archived BLS
January releases for 2013–2026. Each record includes the December reference month,
January effective month, verified 08:30 Eastern release timestamp, URL, extracted
weight/publication evidence and source checksum. Selection requires both effective
month and publication time. January weights cannot enter forecasts before their
February publication. 2010–2012 are excluded because the collected detail is
incomplete and the 2012 release contains a correction notice needing validation.

The method price-updates December relative-importance masses with index relatives.
Residual masses equal their independently observed parent mass less the named
children, with positive base and endpoint checks. The 16 leaves cover the full
basket. Aggregate changes chain across December weight boundaries. Missing data
invalidate that month's reconstruction; a later complete month can recover from
the December anchor without filling the missing observation. Missing December
anchors cannot be silently bypassed.

This follows the BLS guidance to update relative importance for price change and
split calculations at weight changes. Relative-importance weights are rounded;
seasonally adjusted components do not necessarily aggregate exactly to a separately
adjusted total. Sources: [BLS relative importance methodology](https://www.bls.gov/cpi/tables/relative-importance/),
[BLS calculation handbook](https://www.bls.gov/opub/hom/cpi/calculation.htm), and
[January 2025 archived release](https://www.bls.gov/news.release/archives/cpi_02122025.htm)
(the other annual release URLs are in `weight_catalog.json`).

All CPI component, parent and reference levels were fetched in one FRED batch,
including the legacy education/apparel series needed for a fair source comparison.
Both adjusted and unadjusted series have saved metadata and file checksums.
These are **latest revised observations**, not historical release vintages or an
atomic database snapshot. Existing production/cache inputs are not overwritten.

## Independent reconstruction

No parameters were fitted to headline/core reconstruction. Residual identities are
constructed, but the headline/core references are independent published series.
The retrospective reconstruction uses each year's weights after publication; it
is a math/source validation, not an as-of historical forecast.

MAE in percentage points, 43 common available months from January 2023–August 2026:

| Series | Fixed 2024 YoY weighting | Dated index aggregation |
| --- | ---: | ---: |
| Adjusted headline | 0.142822 | 0.031228 |
| Adjusted core | 0.076371 | 0.009994 |
| Unadjusted headline | 0.148665 | 0.000220 |
| Unadjusted core | 0.077371 | 0.000124 |

Across all 152 scored months, adjusted headline/core MAE is 0.032501/0.006925.
Unadjusted maximum absolute error is 0.000760/0.000512. All available residual
masses are positive (minimum 0.010908 adjusted and 0.011131 unadjusted).
October 2025 is missing in the fetched inputs and is not filled. The near-exact
unadjusted reconstruction supports the weighting math; the adjusted discrepancy
is consistent with seasonal aggregation differences and does not prove that every
remaining difference comes from that cause.

## Paired forecast replay

`inflation.backtest.index_basket_forecasts` compares legacy 17, fixed-weight 16 and
dated-index 16 baskets using the same refreshed CPI sources, cached non-CPI
predictors and expanding monthly training origins. Each origin uses observations
through its stated training month. Weight availability is conservatively evaluated
at the following month end; this is explicitly **not daily production cadence**.
The default live frozen training cutoff is not replicated.

The new candidate trains on chained leaf/residual YoY series, converts item YoY
forecasts back to index levels, and projects the last observed published aggregate
using its basket-relative change. Anchoring uses only the origin's actual index,
not a future target or fitted reconciliation error. Points and bootstrap samples
use the identical aggregation map. All arms retain the existing independent-item
bootstrap, so this does not claim to fix #40 or calibrate live intervals.

There are 258 common origin/target/horizon rows, with 87 one-month observations.
The candidate records six skipped rows: three targets lacking October 2025 actuals,
and three forecasts whose October origin has no complete index anchor. The first
three also lack actuals in the controls; the additional three control rows are
excluded from **every** paired score. Full and paired outputs are saved separately.

Recent one-month results (40 observations since January 2023):

| Measure | Legacy 17 | Fixed 16 | Dated index 16 |
| --- | ---: | ---: | ---: |
| Headline MAE, pp | 0.327747 | 0.346480 | **0.295642** |
| Core MAE, pp | 0.130956 | 0.127146 | **0.096931** |
| Headline 90% bootstrap coverage | 67.5% | 55.0% | 62.5% |
| Core 90% bootstrap coverage | 95.0% | 90.0% | 92.5% |
| Headline mean threshold Brier score | 0.069030 | 0.069337 | **0.064737** |

Recent two-/three-month candidate headline MAE is 0.482884/0.625674 and core
0.169093/0.232627. Saved summaries include bias, RMSE, width, interval score and
Brier diagnostics. Brier uses the existing normal approximation from bootstrap
intervals for a comparable diagnostic; it is not the live calibrated probability.

The improvement is not uniform. All-period one-month headline MAE barely improves
(0.358699 → 0.356732), while core worsens (0.200291 → 0.206334). In 2020–2021,
headline worsens 0.490614 → 0.533394 and core 0.358865 → 0.418888. All-period
headline Brier worsens 0.054283 → 0.060700. Recent headline coverage remains well
below 90%, and longer-horizon coverage is weaker. These are material reasons to
retain the candidate as research rather than switch production.

The updated legacy scores differ from #37 because this experiment aligns CPI
retrievals, recomputes residuals, uses the available 2012-12 onward training history,
and scores only paired rows. They must not be compared across reports as if only
the aggregation formula changed. This is development evidence, not an untouched
holdout or a statistically established accuracy gain.

## Reproduce and remaining gates

```sh
# Optional explicit network refresh into research files only:
PYTHONPATH=src .venv/bin/python -m inflation.backtest.index_basket_validation --fetch
# Cached input replay:
PYTHONPATH=src .venv/bin/python -m inflation.backtest.index_basket_validation
PYTHONPATH=src .venv/bin/python -m inflation.backtest.index_basket_forecasts
PYTHONPATH=src .venv/bin/pytest tests/inflation/test_index_basket.py -q
```

Artifacts, source extracts, input receipts, forecast rows and code/input hashes:
`results/backtest/inflation_index_v1/`. Research basket tags remain incompatible
with the production backtest/calibration writer.

Before promotion: reproduce actual daily target/release timing (#39), current
training cadence (#38), first-release error/calibration vintages (#28), and joint
recursive uncertainty (#40). Revisit shock robustness on common origins. Then
version both models/calibrators and test report/Fed mappings as required by #42.
The next actionable TODO remains #39; #42's open promotion requirements stay on
#42 rather than being marked complete by this research replay.

Validation: **873 tests passed**, with 29 existing warnings. Eight new cases cover
publication timestamps, annual chaining, missing-month recovery without filling,
positive residuals, partition order, identical point/sample aggregation, future
actual isolation, core exclusions and archived weight evidence.

## Production-conditions gate (pre-registered 2026-09-28, before the replay ran)

Prerequisites #39, #38, #28 and #40 are complete, so the candidate is retested
under production conditions on item 28's release-causal harness:

- **Inputs:** archived ALFRED release vintages only. The four index series the
  legacy basket never used (`CPIAPPSL`, `CUSR0000SACL1E`, `CUSR0000SASLE`,
  `CUSR0000SEEB`) are archived first. Each cadence date sees only values
  published before it, and annual weights only after their verified publication.
- **Cadence and policy:** the 15th of each month, current-month target, horizon
  from the last released CPI. `production_frozen` (the live frozen December 2022
  policy, 2023-01→2026-08) and `causal_expanding` (2019-01→2026-08).
- **Arms:** the legacy 17-item basket (item 28's replay, unchanged) and the
  dated-index 16-item basket: item models trained on the as-of chained leaf and
  residual series, forecasts mapped to headline/core through the dated index map
  anchored at the last observed published aggregate.
- **Targets:** item 28's certified first-release headline/core YoY; the same rows
  for both arms (paired: both finite).
- **Intervals and probabilities:** each arm's own release-causal conformal band
  and threshold probabilities, built only from its errors released before the
  forecast date (item 28's `causal_calibration`), plus the item bootstrap.

**Promotion requires all of:**

1. **Point, production policy:** candidate MAE ≤ legacy MAE for headline and core
   on `production_frozen`.
2. **Point, expanding:** candidate MAE ≤ legacy MAE for headline and core on
   `causal_expanding` overall.
3. **Shock robustness:** on `causal_expanding` targets in 2020–2021, candidate MAE
   no more than 10% above legacy for headline and core. The 10% tolerance was set
   knowing the earlier revised-data replay found +9% headline and +17% core.
4. **Intervals:** candidate release-causal 90% interval score ≤ legacy's for
   headline and core on both panels, on rows where both have a band.
5. **Probabilities:** candidate mean headline Brier over thresholds with both
   events and nonevents ≤ legacy's on both panels.

Absolute 90% coverage is reported but not gated: item 28 found the legacy
calibrated band fails it (77–79%), so a relative comparison is the fair test of
replacing one basket with the other. If any requirement fails, the candidate stays
research and the failing evidence is recorded here.

## Production-conditions result (run 2026-09-28): not promoted

`PYTHONPATH=src python -m inflation.backtest.index_basket_release_causal` (about
10 minutes; outputs in `results/backtest/inflation_index_release_causal/`). The
four new vintage archives are in `data/processed/inflation_index_vintages/`
(verified receipts; realtime end 2026-09-18, matching item 28's caches).

**Every requirement fails.**

| Requirement | Legacy | Candidate | Result |
|---|---|---|---|
| 1. MAE, production policy (42 rows): headline / core | 0.228 / 0.124 | 0.229 / 0.130 | fail |
| 2. MAE, expanding (90 rows): headline / core | 0.199 / 0.174 | 0.232 / 0.222 | fail |
| 3. MAE, 2020–21 expanding (24 rows): headline / core | 0.177 / 0.266 | 0.330 / 0.422 | fail (+86% / +59%) |
| 4. 90% interval score, production: headline / core | 2.02 / 0.87 | 1.78 / 0.85 | pass |
| 4. 90% interval score, expanding: headline / core | 1.42 / 1.65 | 2.17 / 2.57 | fail |
| 5. Mean headline Brier, production / expanding | 0.088 / 0.027 | 0.085 / 0.038 | fail (expanding) |

By period on the expanding panel, the candidate's headline MAE is lower only
from 2023 (0.196 vs 0.217; core 0.121 vs 0.123). The revised-data replay's recent
gain (0.328 → 0.296) largely disappears with real-time vintages and the frozen
production policy. The candidate is positively biased (+0.04 to +0.09 pp) where
legacy is near zero.

**Likely cause of the shock weakness:** the publication-dated weight catalog
starts with the 2013 release, so chained item history begins in December 2013.
The candidate trains on 108 months under the frozen policy against legacy's 167,
and an expanding 2020 fit sees about six years. The same five items fall back to
AR(1) in both arms (four are configured without predictors; used vehicles lacks
Manheim vintages), so fallbacks do not explain the gap.

One cadence (2026-01-15) is skipped for the candidate in both panels: the missing
October 2025 index leaves a residual mass undefined, and nothing is filled.

The default basket stays in production. Extending the weight catalog to 2010–2012
(excluded above for incomplete detail and a corrected 2012 release) is the obvious
way to remove the training-length handicap before any retest.
