# Uncertainty calibration by horizon

Item #8 evaluated locally on 2026-09-12. **No new interval or probability policy
is promoted to production.** The release-aware comparisons identify a promising
payroll interval candidate, but unemployment coverage and probability skill do
not support a general replacement. This change fixes GDP replay timing and a
false-success inflation validation gate, and makes the GDP interval source
explicit in forecast receipts.

## Corrections implemented

GDP conditional replay previously trained on earlier target quarters without
checking when their outcomes were released. It could also include forecasts made
on or after the release, and its documentation overstated coverage guarantees.
It now uses only earlier-quarter outcomes released strictly before each forecast,
with historical forecasts themselves strictly before release. Missing or
conflicting release dates fail closed; duplicate target/date keys are rejected.
History row and unique-quarter counts and fallback reasons are saved. An optional
minimum-quarter guard supports controlled comparison without conflating it with
the timing-only correction. Degenerate scale fitting is guarded.

On the 335 non-COVID prerelease GDP dates, timing correction preserves 92.84%
coverage while reducing mean width from 8.506 to 8.265 GDP percentage points and
interval score from 9.904 to 9.642. This is a replay/fallback correction: the live
GDP headline normally uses a pooled out-of-sample interval that overrides the
conditional band. It is **not a measured improvement to the emailed interval**.
The fixed first-history floor and row weighting remain legacy choices, not
claimed optimal estimators.

Daily GDP receipts now record the interval source, nominal level, probability
source and whether horizon calibration is active. Invalid or reversed calibrated
bounds cannot overwrite an available fallback interval. Normal valid interval
precedence remains pooled OOS, then conditional, then bootstrap. Bootstrap
probabilities retain their existing policy.

Inflation's validation command printed three failed Brier checks but still
exited successfully because its final verdict enforced only coverage. It now
enforces all documented interval and probability checks; missing, duplicate or
nonfinite required metrics fail closed. The corrected command exits **1** on
exactly the same metric CSV. Both the old false-success result and the corrected
failure are preserved. Forecasts and probability calculations were not changed.

## Horizon experiments

GDP reuses the selected item #6 trajectory (361 prerelease forecasts across 42
quarters). Labor reuses item #7's equal-weight payroll forecasts and item #4's
unemployment vintage replay. GDP predictors/components remain revised values
with approximate publication lags; labor predictors use available ALFRED
vintages. Point forecasts are held fixed.

Candidate distributions are pooled signed residuals, matching-horizon residuals,
and a simple distribution of earlier actual outcomes. Signed residuals are
**actual minus forecast**, so adding their quantiles preserves directional bias.
Each pool contains at most one error per economic target period, selected before
checking availability. Only first-release outcomes known strictly before the
forecast date enter training. A minimum of twelve unique outcomes is required;
missing history remains explicit.

Payroll/unemployment use 28/14/7/1-day horizons and expanding/12/24/36-month
windows. GDP uses 1–7, 8–21, 22–45 and 46+ day buckets with expanding/12/24-quarter
windows. Pooled labor history selects the last target-month grid forecast;
pooled GDP selects the last prerelease grid forecast. These grids do not reproduce
historical daily refit cadence or the actual final receipt. Quantiles are empirical,
with no finite-sample or conditional-coverage guarantee.

We score 80% and 90% coverage, mean width and the interval score together. The
interval score penalizes both wide bands and misses outside the band; lower is
better. Threshold probabilities use the same residual/outcome distribution and
are compared with prior-outcome event frequencies using Brier scores. Event
counts expose thresholds with little or no observed variation.

Available-data counts and common-date metrics are both retained. The following
90% results since 2023 use identical dates across all candidate methods/windows:

| Target / matching-horizon window | Dates / unique periods | Coverage | Mean width | Interval score |
| --- | ---: | ---: | ---: | ---: |
| Payrolls, 12 months | 174 / 44 | 78.2% | 307.4K | 541.4K |
| Payrolls, 24 months | 174 / 44 | 89.7% | 408.7K | 517.0K |
| Payrolls, expanding | 174 / 44 | 100% | 1,684.8K | 1,684.8K |
| Unemployment, 12 months | 121 / 31 | 77.7% | 0.367 pp | 0.588 pp |
| Unemployment, 24 months | 121 / 31 | 82.6% | 0.445 pp | 0.721 pp |
| GDP, 12 quarters | 128 / 14 | 87.5% | 8.881 pp | 10.467 pp |
| GDP, 24 quarters | 128 / 14 | 96.9% | 9.894 pp | 9.951 pp |

The 24-month payroll band is a useful candidate: it improves coverage and interval
score versus twelve months. Expanding payroll history retains pandemic-tail
errors and produces excessive width. Unemployment remains undercovered despite
widening; GDP's wider 24-quarter band trades coverage against width. These
results do not establish that a candidate beats the currently emailed OOS bands,
which were calibrated using different forecast histories.

Probability results prevent a combined interval/probability promotion. For
payrolls, matching-horizon rolling-24 residual probabilities have Brier scores
0.2370 for >200K, 0.0682 for <0K, and 0.1702 for <100K. The simple historical
frequencies score better on all three: 0.2209, 0.0644 and 0.1507. Unemployment
and GDP results are mixed by threshold. No single candidate wins jointly.
Unemployment model errors begin in 2023; its warmup and the longer actual-outcome
baseline history are reported rather than hidden. Claims calibration remains
unsupported by a configured vintage replay until backlog #11 is resolved.

## Existing validation gates

All three legacy calibration commands were run, with the following interpretation:

| System | Result | What it validates |
| --- | --- | --- |
| GDP | PASS | Eight legacy walk-forward quarters; 90% coverage 87.5%, 80% 75%; probability decision KEEP. |
| Labor | PASS | Twenty-four legacy payroll months; 90% coverage 95.8%, 80% 83.3%. Does not cover unemployment or claims. |
| Inflation, corrected enforcement | **FAIL** | Existing Brier regressions at >3%, >3.5%, >4%; metric calculations unchanged. |

The GDP and labor passes concern older artifacts, not the newly tested current
models and horizon/vintage policies. GDP's probability candidate selection uses
the same short evaluation window, and some gate metrics have differing missingness
denominators. Details and input fingerprints are in
[the gate audit](uncertainty-validation/legacy_gates/audit.md).

No existing shared calibration math is changed. The failed inflation gate is
recorded honestly; no threshold is relaxed and no candidate is wired around it.

## Verification, evidence and next work

The full repository suite passes **544 tests**, with 14 existing dependency
warnings. New checks cover future/same-day outcome exclusion, duplicated targets,
conflicting release dates, order independence, history minima, error signs,
common-grid scoring, invalid interval fallback, degenerate scale fitting, and
inflation gate enforcement. No cached model, signal, production error store, or
input data is overwritten, and no network pull, email or deployment is performed.

Saved evidence includes the dated interval/probability rows, coverage/width/score
and Brier tables, timing-only comparisons, metadata and gate logs. Large CSVs
are compressed losslessly; pandas reads the `.csv.gz` files directly.

Reproduce from the repository root:

```sh
.venv/bin/python -m labor.backtest.horizon_calibration
.venv/bin/python -m gdp.backtest.horizon_calibration
.venv/bin/python -m labor.backtest.uncertainty_comparison
.venv/bin/python -m gdp.backtest.calibration_validation
.venv/bin/python -m labor.backtest.calibration_validation
.venv/bin/python -m inflation.backtest.calibration_validation  # expected exit 1 on saved inputs
.venv/bin/python -m pytest -q
```

The evidence supports further testing of separate interval and probability
policies, with dated errors from matching production models/cadence. Existing
backlog #12/#13 cover missing GDP vintages and cadence fidelity; new #19 tracks
probability-gate regressions and calibration promotion requirements. The next
scheduled item is #9, operational monitoring and recovery.
