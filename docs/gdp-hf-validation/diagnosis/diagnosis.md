# GDP high-frequency adjustment diagnosis

Source: `docs/gdp-component-validation/selected.csv`, the selected item #5 model. Only forecasts strictly before release are included (`days_to_release > 0`): 361 dates, comprising 207 development dates before 2023 excluding the three COVID quarters, 128 dates since 2023, and 26 excluded COVID dates. These are repeated forecasts, not 361 independent economic outcomes.

The attribution holds component forecasts fixed and subtracts the recorded HF adjustment. It uses revised component outcomes and approximate GDP shares. It does not reconstruct exact BEA chain-weight contributions, component first releases, or the ensemble weights that a different historical HF policy would have learned.

| Component | Development MAE improvement | Since-2023 MAE improvement |
|---|---:|---:|
| Net exports | -0.0802 | -0.0900 |
| Nonresidential investment | -0.0156 | -0.0194 |
| PCE goods | +0.0370 | +0.0304 |
| PCE services | +0.0232 | +0.0255 |
| Residential investment | +0.0122 | -0.0026 |

Units are GDP percentage points; positive means the adjustment reduces component weighted MAE. Inventories and government have no HF adjustment. Goods now benefit under the selected item #5 model, despite harm under the earlier bridge specification: HF policies need revalidation when the base model changes.

## Why residential repeatedly reaches its cap

An isolated reconstruction fits the residential bridge and HF ridge equations at the source replay's dated training cutoffs. Across 88 distinct fits, clipped reconstructed adjustments match all 361 saved adjustments exactly (maximum gap zero). Raw coefficient, standardized-feature and contribution rows are saved in `residential_raw.csv`.

Residential reaches the native-unit ±1.5 cap on 95/207 development dates (45.9%) and 57/128 recent dates (44.5%). All 57 recent cap hits are negative. The recent mean yield-curve coefficient is +1.770 residential-growth points per standard deviation, and the yield-curve standardized level averages -1.117. Its mean contribution is -2.137 residential-growth points. Financial conditions offset this by +0.334 points on average. The resulting raw absolute nudge averages 1.814 points and reaches 6.095; clipping repeatedly truncates the persistent negative yield-curve signal.

This identifies an arithmetic cause, not proof of an economic causal relationship. Standardizing against a long historical yield-curve sample makes a prolonged low or inverted curve a persistent negative signal. A quarter-average slope is also a different housing signal from mortgage financing costs. The present model does not distinguish those mechanisms.

The cap is in each component's own units, not headline GDP points. Residential's 0.04 weight limits its headline impact to ±0.06 points, while a contribution-unit component such as net exports can move headline GDP by ±1.5 points. High residential cap frequency does not justify increasing the cap: its recent adjustment is slightly harmful despite that small headline limit.

## Policy candidates and infrastructure follow-up

1. Screen disabling HF for net exports and nonresidential investment, individually and jointly. Both are harmful in development and recent attribution, so this is a stronger initial candidate than tuning only the residential cap. Confirm with full replay and newly learned ensemble weights.
2. Retain goods and services in the first screen. Test residential shrinkage or a smaller cap only as a separate sensitivity; the development/recent evidence is mixed. Avoid enlarging the residential cap merely to reduce saturation counts.
3. Consider contribution-based caps or residual-scale shrinkage for coherent risk limits across growth-unit and contribution-unit components. A cap alone is not a skill gate.
4. The reviewed baseline fits HF to in-sample bridge residuals, not rolling out-of-sample residuals at matching forecast horizons. Its explanatory comment claims skill gating, but coefficient acceptance in the class is based on data availability/minimum observations, with no automatic out-of-sample component gate. A later enhancement should train/evaluate on dated, horizon-matched bridge errors.
5. Baseline standardization uses the full available HF history excluding COVID, whereas each component's ridge fit uses its smaller common residual/feature sample. With no intercept, differences in centering and sample coverage can alter the implied level adjustment. Evaluate standardization on the common fit sample; do not assume it improves forecasts without replay.
6. Baseline `pct_change` calls do not specify `fill_method`. The current environment preserves a missing quarter in a direct test; there is no demonstrated current forward-fill defect. Older pandas defaults can fill missing values, so explicitly request `fill_method=None` and test missing-quarter behavior to make the policy version-independent.
7. Record raw nudges, clipped nudges, feature contributions, cap-hit status, fit sample dates and disabled-component reasons prospectively. The isolated reconstruction was needed because the saved trajectory contained only clipped adjustments.

Reproduction:

```sh
PYTHONPATH=src .venv/bin/python -m gdp.backtest.hf_diagnosis \
  --trajectory docs/gdp-component-validation/selected.csv \
  --out results/backtest/gdp_hf/diagnosis
```

The command accepts explicit monthly, quarterly, daily and configuration paths. `diagnosis.json` records their SHA-256 fingerprints and key source-code fingerprints. A nonzero reconstruction gap means current model code no longer reproduces the historical source trajectory; that mismatch must remain visible.
