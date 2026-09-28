# Core CPI definition correction — #36

Implemented locally on September 17, 2026. Core points, bootstrap samples and
intervals now exclude **food and energy**. Headline aggregation and item forecasts
are unchanged. No deployment, data refresh, production refit or email occurred.

## Compatibility and migration

The aggregation definition is `cpi_ex_food_energy_v2`. Historical forecasts and
legacy error files retain their original values. A separate corrected-core
walk-forward file supplies core calibration; unstamped and legacy core recap rows
are excluded. New forecast history, recaps, signals and calibrator metadata carry
the definition. Recaps inherit the definition of the final forecast, rather than
being certified merely because the recap ran after this code change.

Loading an existing model bundle replaces incompatible core calibration in memory
while retaining headline calibration and fitted item models. Monthly calibrated
interval application also enforces this check. Subsequent monthly fits persist the
new calibrator normally. Missing compatible core errors leave core bootstrap bands
in place, and core signal metadata no longer inherits headline's calibration flag.
The active error-frame checksum is included in calibration metadata.

Walk-forward rebuild entry points update the dedicated corrected-core source.
The initial corrected-core file is checked in with the change, so migration does
not depend on a network pull or a first deployment refit. Monthly forecast item
columns remain reusable: the daily engine aggregates those items itself.

## Paired evidence

Recomputed both definitions on identical cached data, specifications, origins and
bootstrap seeds. There are **258** forecast/target/horizon rows, starting with the
January 2019 origin. **210** remain in the corrected calibration store after the
existing COVID exclusion. The old and corrected headline points and bootstrap bands
match exactly.

| Core forecast horizon | All-period MAE, old → corrected | Since-2023 MAE, old → corrected |
| --- | --- | --- |
| 1 month | 0.321 → 0.179 pp (87 rows) | 0.239 → 0.113 pp (40 rows) |
| 2 months | 0.446 → 0.325 pp (86 rows) | 0.329 → 0.192 pp (40 rows) |
| 3 months | 0.577 → 0.465 pp (85 rows) | 0.431 → 0.282 pp (40 rows) |

These are **revised-data, expanding-origin research results**, not first-release
or exact production-cadence validation. They establish the arithmetic impact on
this sample. Existing live training, component taxonomy, residual allocation and
bootstrap limitations are unchanged (#37–40). Rebuilding definition-compatible
errors does not establish that the resulting intervals are well calibrated.
For example, corrected all-period three-month bootstrap coverage is still only
47.1% for nominal 90% intervals. #28/#34 retain release-aware calibration work.

## Saved report and Fed impact

Restating only the saved September 17 item vector:

- Core: **2.576723% → 2.560665%**; headline remains **3.754490%**.
- Corrected-core legacy-method calibration gives an illustrative one-month 90%
  interval **[2.208%, 2.762%]**; it is not independently validated coverage.
- The saved Fed model's nowcast hike probability changes **55.782% → 55.697%**;
  the rounded meter remains **77.7**, and the call remains **hike**.
- Observed-data and market views have no dependency on this aggregation change.

The impact artifact preserves the item vector, Fed feature vector, model and input
hashes. This is a restatement for comparison, not a replacement observed forecast.
The first live day can show a mechanical core change versus an old-definition
history row; the historical value is intentionally not rewritten.

## Reproduce and verify

```sh
PYTHONPATH=src .venv/bin/python -m inflation.backtest.core_definition_validation
PYTHONPATH=src .venv/bin/python -m inflation.backtest.core_definition_impact /path/to/saved_fed_monitor.json
PYTHONPATH=src .venv/bin/python -m pytest tests/inflation/test_core_definition.py -q
```

Artifacts: `results/backtest/inflation_core_v2/`. The impact example uses the
September 17 email-disabled deployment smoke artifact with the matching Fed model.
Nine focused tests cover exclusions, headline reconciliation, empty-core behavior,
legacy error rejection, model-bundle migration, interval migration, daily/monthly
paths, history/recap definition stamps and backtest-source updates.

Final full-suite verification: **853 passed**, with 29 existing warnings
(legacy vintage fixtures and plotting dependencies). Working changes remain local.
