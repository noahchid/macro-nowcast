# GDP component forecasts from actual releases

Implemented locally on 2026-09-12. The selected specification changes net exports
and goods consumption, retains explicit legacy-proxy fallbacks, and fixes the
live current-quarter data join. No production deployment or model-bundle write
was performed. A quarterly refit is required to apply the new configuration.

## Attribution and selection

The baseline replay contains 370 dates across 42 quarters and matches item #4's
forecasts. The component ledger reconciles bridge error into weighted base-model
errors, HF adjustments, fixed-share aggregation differences, and revised-versus-
advance differences; the ensemble blend is a separate term. All 370 identities
reconcile within 7.1e−15. This is model accounting with approximate shares, not a
reconstruction of BEA chain-weight contributions or component first releases.

Trade, inventories and goods consumption had the largest recent weighted errors.
Three economically specified candidates were screened with factor/Kalman
forecasts and weights held fixed, followed by full replays for trade alone and
trade plus goods. No coefficient grid search was used. The full replay refits
bridge models, HF residual adjustments, ensemble weights and interval estimates.

![Recent component errors](gdp-component-validation/component_errors.png)

Selected changes:

- **Net exports:** quarterly-average trade-balance change in billions of dollars,
  replacing percentage change of a generally negative balance. It remains a
  regression predictor of a GDP contribution, not a direct conversion of dollars
  into real GDP points. Source: existing [BOPGSTB](https://fred.stlouisfed.org/series/BOPGSTB).
- **Goods consumption:** annualized growth of quarterly-average real PCE levels,
  replacing nominal retail-sales monthly growth while retaining auto sales,
  confidence and autoregressive controls. Total PCE is mapped statistically to
  goods growth; its full growth is not assigned to both goods and services.
  Source: existing [PCEC96](https://fred.stlouisfed.org/series/PCEC96).
- **Inventories remains experimental:** acceleration of combined wholesale and
  retail ending stocks improved recent component MAE from 1.000 to 0.644 GDP
  points, but worsened the 2016–2022 development period from 1.132 to 1.283.
  It was not promoted. Nominal distribution-sector stocks are only a proxy for
  real inventory investment and omit manufacturing/valuation adjustments.

All 30 raw FRED series remain in the pull contract. No new raw data source was
needed. Derived feature construction is shared by daily inference, quarterly
fitting and replay. Factor inputs retain their original ordinary averages.

## Full paired results

Scores below use identical dates strictly before the advance release. Same-day
forecasts without intraday timing remain outside these predictive comparisons.
Errors and bias are forecast minus advance actual, in GDP percentage points.

| Sample / metric | Baseline | Selected trade + goods |
| --- | ---: | ---: |
| Non-COVID MAE, 335 dates / 39 quarters | 1.581 | 1.497 |
| Non-COVID RMSE | 2.172 | 2.035 |
| Non-COVID bias | −0.111 | −0.276 |
| Since-2023 MAE, 128 dates / 14 quarters | 1.273 | 1.134 |
| Since-2023 RMSE | 1.553 | 1.392 |
| Since-2023 bias | −0.121 | −0.453 |
| Final pre-release forecast per non-COVID quarter, MAE | 1.542 | 1.490 |
| All-history MAE including COVID, 361 dates | 2.608 | 2.455 |

Trade alone produces non-COVID MAE 1.545 and recent MAE 1.136, but worsens the
final forecast per quarter. Trade plus goods gives the stronger overall result.
Recent trade component error falls from 1.691 to 0.840 GDP points and goods from
0.990 to 0.479. **Downward headline bias increases**, which remains a tradeoff to
watch rather than a reason to claim uniform improvement.

Repeated weekly forecasts are correlated. A 5,000-draw paired quarter bootstrap
across the 39 non-COVID quarters gives a descriptive 90% interval of
**−0.229 to +0.040** for selected-minus-baseline MAE change (point estimate −0.085).
It spans zero and does not correct for candidate selection or revised inputs.
The improvement is promising development evidence, not established prospective
skill or a claim of statistical certainty.

Conditional interval coverage outside COVID moves from 92.2% to 92.8%, with
mean width shrinking from 10.30 to 8.51 points. Including COVID, coverage moves
from 88.1% to 87.3%, below the nominal 90% target. Bootstrap and conditional
diagnostics are both saved. Calibration code was not changed; coverage/width
and bias still require follow-up under item #8.

## Live behavior and missing releases

The previous live join used only quarters with a quarterly GDP outcome, dropping
the current quarter's monthly predictor row. It now preserves that row. An
isolated old-bundle smoke changes bridge 0.693→0.800 and ensemble 1.805→1.826,
with factor/Kalman predictions unchanged. This is an operational check, not an
accuracy result.

New direct-release predictors look up the requested quarter explicitly. Missing
values cannot silently become the previous quarter's feature. Each selected
component also fits its legacy proxy model. When release inputs are missing,
that backup supplies the point forecast and its own bootstrap residuals; primary
HF adjustments are skipped for that component. Daily forecast receipts record
fallback choices and monthly source coverage.

The final selected replay uses primary forecasts on all 370 dates, with zero
release fallbacks, and matches the trade-plus-goods experiment's points and
intervals. A separate in-memory fit on the local cached inputs exercises missing
Q3 trade/PCE releases: exactly those two components use backups, all seven
forecasts remain finite, and the interval is finite. No model, signal, or input
file was overwritten by either smoke test.

Inventory proxies require wholesale and retail observations from the same month.
An incomplete quarter's latest observed stock is explicitly a flat-completion
proxy, not an observed quarter-end. Missing quarters are not filled, and real-PCE
growth requires positive levels. Such proxies remain estimates based on actual
released observations; they are not the eventual quarterly GDP actual.

## Remaining limitations found during this work

The [source audit](gdp-component-validation/source_audit.md) identifies legacy
mislabels: `MNFCTRSMSA` is manufacturers **sales**, `NEWORDER` is core capital-goods
**orders**, and `MANEMP` is employment rather than PMI. Configuration comments
now say so; a deliberate cache/alias migration is item #15.

`FGEXPND` is quarterly current expenditures, yet the generic monthly masking can
make it appear available too early. GDP also retains revised historical inputs
and component labels. This source-frequency problem and complete GDP input
vintages remain unresolved (#15 and #12). The selected comparisons preserve the
same unchanged government/factor information, but must not be called fully
real-time validation.

Another existing issue appears on 32 baseline dates: Kalman is unavailable while
its stored weight is positive. The two-model point path does not normalize the
remaining weights, whereas the sample mixture does. This policy was preserved
in both experiments and is recorded separately as #16 to avoid confounding the
component comparison. The screening calculation matches that existing policy.

## Evidence and reproduction

[Full comparison](gdp-component-validation/experiment_summary.json),
[candidate screens](gdp-component-validation/candidate_summary.json),
[baseline attribution](gdp-component-validation/component_summary.json),
[selected forecasts](gdp-component-validation/selected.csv),
[selected input manifest](gdp-component-validation/selected.manifest.json), and
[selected fallback smoke](gdp-component-validation/selected_live_smoke.json)
are saved with the detailed ledgers and source audit. The original component
configuration is retained as `baseline_config.yaml`.

With the matching local cached inputs:

```sh
PYTHONPATH=src .venv/bin/python -m gdp.backtest.component_candidates
PYTHONPATH=src .venv/bin/python -m gdp.backtest.nowcast_trajectory --start 2016-01-01 --n-boot 200 --advance-path results/backtest/release_scorecards/gdp_advance_refreshed.csv --out gdp_components/selected.csv
PYTHONPATH=src .venv/bin/python -m gdp.backtest.component_experiment_report
```

The screen pins the original configuration to commit `1980563`; the comparison
also expects the preserved baseline/trade/trade-goods CSVs. Custom component
specifications can be replayed with `--component-config`, without changing the
default config. Research outputs do not overwrite production models or send email.

Validation: **450 tests pass**, including attribution identities, current-quarter
input preservation, partial/missing-month handling, raw-pull contract preservation,
release fallback bootstrap/HF behavior, and old-pickle compatibility. Compilation,
whitespace and trajectory fingerprint checks pass. The saved chart was visually
checked.
