# Labor training policy — item 1

Completed locally on 2026-09-11, on `improve/labor-training-policy`. Not deployed.

## Decision

Production monthly refits, weekly claims refits and daily claims self-repair now
use expanding training through the latest available completed target period.
The legacy December 2022 `train_end` is retained for evaluation/backward
compatibility; it no longer truncates production refits. Forecast feature
construction, models, COVID handling, ensemble weighting and calibration
algorithms are unchanged in this item.

Expanding training is the first correction because it removes the frozen-cutoff
mismatch and matches the training-window approach of existing expanding OOS
calibration backtests. This is not a claim that it is the most accurate window.
Rolling ten-year fits are stronger candidates for both monthly targets, but
should be promoted only after predictor-date alignment (item 2) and validation
of their policy-specific errors and uncertainty. Equal NFP weights and existing
calibration limitations remain for items 7 and 8.

## Comparison

Identical one-observation-ahead forecast dates, 2023 onward, using the cached
production input snapshot available September 10. These are **revised-data,
pseudo-out-of-sample diagnostics**, not release-vintage or untouched holdout
results. The candidates were inspected together; no statistical significance or
prospective skill claim is made. Live partial-month forecasts are not fully
replayed here (items 2 and 4).

Mean absolute errors; payrolls/claims are in thousands of people and unemployment
is in percentage points. All candidates produced forecasts on all common dates.

| Target | Dates | Frozen 2022 | Expanding (selected) | Rolling 5 years | Rolling 10 years | Simple baseline |
|---|---:|---:|---:|---:|---:|---:|
| Payrolls | 44 | 143.1 | 98.6 | 87.7 | 82.2 | 80.2 |
| Unemployment | 43 | 0.802 | 0.387 | 0.153 | 0.155 | 0.088 |
| Claims | 192 | 11.026 | 11.017 | 10.821 | 11.174 | 8.544 |

Baselines: trailing three payroll changes, last unemployment reading, trailing
four weekly claims readings. Their strong results show that correcting the
training policy does not solve labor model quality by itself.

The selected policy lowers payroll MAE by 31% and unemployment MAE by 52%; claims
is essentially unchanged. Bias improves from -130.6K to -44.8K for payrolls and
from +0.801pp to +0.386pp for unemployment. On the 2025-onward subset, payroll
MAE improves from 133.5K to 98.1K and unemployment from 1.229pp to 0.486pp; claims
remains essentially unchanged. RMSE also improves for all three targets.

[Full metrics and input hashes](labor-validation/training_policy_summary.json)
and [individual predictions](labor-validation/training_policy_predictions.csv)
are retained. Raw inputs are archived locally under
`results/backtest/labor_training_policy/inputs/`.

Reproduce without refitting or overwriting production bundles:

```bash
PYTHONPATH=src .venv/bin/python -m labor.backtest.training_policy \
  --monthly results/backtest/labor_training_policy/inputs/labor_monthly.csv \
  --weekly results/backtest/labor_training_policy/inputs/weekly_hf.parquet
```

## Production boundaries and audit metadata

`labor.training.fit_available` rejects future weekly rows and current/future
monthly target rows, ignores nonfinite targets when finding the latest period,
and passes only the resulting historical frame to fitting. It does not mutate
the input frame or the legacy evaluation cutoff. Replays require the caller to
supply the appropriate as-of data snapshot; dates alone cannot undo revisions.

Each successful fit records its policy, as-of date, input start, latest target
period and the actual fitted sample ranges/counts. A current target can exist
without a complete predictor row. In the smoke test, monthly target data ran
through August 2026 but complete fitted rows ran through July; this distinction
is explicitly recorded rather than described as an August fit. Claims fitted
through September 5, 2026. All previously stopped at December 2022.

## Verification and release status

- 388 tests passed, including available-period boundaries, Eastern-time dates,
  legacy config preservation, failures and rolling/frozen experiment cutoffs.
- Offline monthly and weekly refits passed on cached production data, using an
  isolated output directory; the production bundle was not overwritten.
- Claims self-repair was tested with an intentionally unfitted isolated bundle.
- On identical live inputs, unemployment moved 5.48% → 4.45%, payrolls -3K →
  +137K, and claims 205.5K → 205.3K. These illustrate the code change, not accuracy.
- Existing uncertainty code was retained; interval widths and probabilities were
  not separately optimized or claimed improved. No shared calibration change.
- No production deployment or email was triggered for this item.
