# Legacy uncertainty gates and production wiring audit

Audit executed 2026-09-12 using existing cached artifacts. All three CLI gates were run without daily/refit entry points or network. Their normal CSV/Markdown outputs were copied here with logs and exit codes. Source inspection confirms these validation commands write only report outputs; they do not save models, signals or error stores. Artifact hashes, modification timestamps, date ranges and error signs are in `artifact_inventory.json`.

## Gate results and limits

| CLI | Exit | Evaluation | Result and limitation |
| --- | --- | --- | --- |
| GDP | 0 | 8 ex-COVID quarters, 2024-Q2 to 2026-Q1 | 90% coverage 87.5%, 80% coverage 75%. Probability decision KEEP raw bootstrap. Wired Brier gate compares unchanged baseline probabilities with themselves. |
| Labor | 0 | 24 ex-COVID months, June 2024 to May 2026 | NFP 90% coverage 95.83%, 80% coverage 83.33%; five Brier comparisons pass. This gate does not validate claims or unemployment. |
| Inflation | 0 | March 2024 to February 2026, 69 rows across three horizons | Headline 90% pooled coverage 97.10%; horizon 2 and 3 coverage each 100%. Brier regressions at thresholds 3%, 3.5% and 4% are printed as FAIL but do not fail the CLI. |

`docs/OPERATIONS.md` requires all three calibration gates for dependency updates. The inflation gate docstring specifies Brier no worse than the baseline, but its executable exit status enforces coverage only and reports exceptions separately. An exit of zero is not evidence that every stated criterion passed.

## Artifact vintage, units, and error signs

GDP gate reads 45 rows in `results/backtest/gdp_walkforward_results.csv`, 2015-Q1 through 2026-Q1, using signed `ensemble_error = actual - ensemble_fc` in percentage points. Its saved pooled error store is schema `oos_calibrator/1`, one untagged pool, with no dated individual provenance or release horizon. The gate refits calibration on strictly earlier target-quarter rows, not verified earlier release timestamps.

Labor gate reads 88 rows in `results/backtest/walkforward_nfp.csv`, February 2019 through May 2026. That file's `error = forecast - actual`; calibration stores invert to `actual - forecast`, thousands of jobs for NFP. NFP store has 84 rows through May 2026; unemployment 83 through May 2026; claims 370 through June 6, 2026. These stores have target dates but no actual release timestamps, forecast receipt IDs, first-release versions, or model hashes. The labor gate compares archived baseline/calibrated columns; only the scale-2 bootstrap comparison is rerun with current code/config and cached monthly data. Passing the gate therefore does not validate current calendar-aligned/equal-weight models' calibration.

Inflation gate reads 249 rows, forecast months February 2019 through February 2026, horizons 1–3. Its error convention is `actual - forecast`. Error selection uses target date <= training cutoff; `known_time` for walk-forward rows is assigned from `train_end`, rather than obtained from historical release timestamps. The one live recap is dated May 13, 2026. Forecasts and outcomes from revised historical input panels are not turned into true release-vintage evidence by expanding calibration alone.

All three legacy forecast artifacts lack model/config/code-version tags and initial-release outcome provenance. Their results are useful regression baselines; none demonstrates horizon-specific release-vintage calibration for the recent GDP/labor model changes.

## GDP precedence and integration requirements

`gdp/quarterly_update.py` computes trajectory-based inverse-MSE ensemble weights and fits `conditional_scale` on absolute trajectory errors against advance GDP and raw model disagreement. The trajectory repeats target quarters across dates; this fit currently pools dates and has no release-horizon partition. It then rebuilds `oos_calibrator` separately from the legacy quarterly walk-forward file and stores both states in the fitted bundle.

`gdp/daily_update.py` starts with engine bootstrap intervals, then applies the conditional band to EWMA-smoothed disagreement and updates `gdp_cond_state.json`. Finally, when the pooled OOS calibrator exists, it overwrites the headline interval with that calibrator. Thus the freshly fit trajectory conditional band usually does not determine the emitted interval. Conditional training uses raw disagreement while live uses smoothed disagreement. The warning path says keeping bootstrap CI even when a conditional band was already installed. Threshold probabilities remain engine-bootstrap based; changing interval calibration must not silently imply changed probabilities.

Item 8 should choose and serialize an explicit interval policy, source/model-family identity, error sign, forecast horizon and outcome vintage; apply it once in daily output; and expose fallback reason/sample size. Newly calibrated bands must be tested on exactly that emitted policy, not only the engine's bootstrap or the superseded conditional band. Any new error ledger should select only outcomes published before the prediction cutoff, split first releases from revisions, and prevent correlated daily observations of one target from dominating calibration or coverage gates. Preserve legacy state compatibility and explicit fallback for insufficient horizon samples. Refit/reset or version the conditional EWMA state if its semantics change.

The new common scorecards use `forecast - actual`, opposite to legacy conformal residuals. Convert deliberately at the boundary; an unnoticed sign inversion shifts asymmetric intervals in the wrong direction.

## Additional gate interpretation findings

GDP coverage computes the mean of raw Boolean comparisons across its entire eight-quarter evaluation window. A missing bound or missing outcome compares false and therefore counts as a coverage miss, while its Brier helper drops nonfinite probability/outcome pairs. Those denominators can differ and are not separately reported. If every Brier pair is missing, its NaN result fails the comparison gate. Candidate probability schemes are selected on the same evaluation quarters whose Brier scores determine the reported gate, then the selected scheme is reported as wired. This is selection optimism, not an untouched holdout assessment. In the observed run the selected decision is KEEP, so its wired Brier matches baseline by construction. No GDP source changes were made for these findings.

Labor's empirical coverage, width, and Brier helpers exclude nonfinite entries independently, so a method can appear to pass on a reduced subset unless missing counts and a common comparison cohort are reported. The evaluation cohort additionally prefilters rows with calibrated lower90 bound and one calibrated probability, not every relevant field. All-missing comparisons produce NaN and fail the final gates, but partial missingness can still conceal coverage gaps. The gate itself evaluates the stored calibrated policy rather than choosing a new candidate; those archived results are not an independent holdout if policy tuning used the same months. No labor/shared math source changes were made for these findings.

The inflation enforcement fix retains the original false-success result in this directory. Its corrected rerun appears under `fixed_inflation/`, with exit code 1 and byte-identical metric CSV. Only verdict enforcement and explicit reporting changed; calibration math and forecasts are unchanged. Source hashes and modification dates are recorded separately in `source_inventory.json`.
