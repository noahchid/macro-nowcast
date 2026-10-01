# GDP Kalman accuracy and uncertainty — item 21

Evaluated locally September 16, 2026. The simpler one-factor/AR(1) specification
improves recent Kalman point accuracy but loses ground in the 2020 shock and does
not improve uncertainty consistently. Keep the production specification unchanged.
A four-quarter GDP mean is a useful recent comparator, not a general replacement.

## Experiment and timing

`PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m gdp.backtest.kalman_validation`

The command uses current GDP source contracts and the verified cached ALFRED
inputs from item 12. It selects two dates per target quarter from item 13's grid,
nearest 45 and 14 days before first release, without consulting forecast errors.
Actual lead times are 42–48 and 11–17 days. There are 84 dates over 42 quarters,
2016-Q1–2026-Q2, and 164 fitted model instances (82 distinct scheduled fit keys
per specification). Both model policies produce all 84 forecasts; recorded fit
diagnostics report convergence on all scored dates.

Training snapshots follow the existing scheduled GDP target-vintage gate.
Inference inputs update at each evaluation date. Releases on the cutoff date
are excluded; target-quarter GDP cannot enter training. Each prediction and
analytical band explicitly requests the same target quarter's end. Model input,
configuration, code and cache hashes are frozen and verified after the run.
The replay does not write production models, caches, forecasts or calibration
stores and makes no network requests.

Compare the corrected default two-factor/AR(2) Kalman model, one-factor/AR(1),
last released GDP, mean of four contiguous prior GDP quarters, and a fixed blend
of 75% default Kalman with 25% four-quarter mean. Existing numerical fallback
ladders remain active and fit/prediction diagnostics are saved for every row.
Baselines use GDP values actually available in the cutoff's vintage snapshot.

## Point accuracy

MAE in annualized GDP percentage points. Each row uses the same finite dates for
all five policies; each horizon supplies one forecast per quarter.

| Window / approximate lead | Default | One-factor | Last GDP | Four-quarter mean | 25% mean blend |
|---|---:|---:|---:|---:|---:|
| All, 45 days (42 quarters) | 2.787 | 2.718 | 4.458 | 3.482 | 2.859 |
| All, 14 days (42) | 2.649 | 2.654 | 4.490 | 3.484 | 2.763 |
| Excluding 2020-Q1/Q2/Q3, 45 days (39) | 1.791 | 1.506 | 2.248 | 1.664 | 1.650 |
| Excluding those quarters, 14 days (39) | 1.549 | 1.376 | 2.289 | 1.667 | 1.477 |
| Since 2023, 45 days (14) | 1.881 | 1.608 | 1.571 | 1.000 | 1.570 |
| Since 2023, 14 days (14) | 1.383 | 1.278 | 1.587 | 1.015 | 1.205 |
| Since 2025, 45 days (6) | 2.269 | 2.106 | 1.793 | 1.338 | 2.036 |
| Since 2025, 14 days (6) | 1.897 | 1.791 | 1.966 | 1.367 | 1.764 |

During the three shock quarters, the one-factor MAE worsens from 15.73 to 18.47
at the earlier horizon and from 16.94 to 19.27 at the later horizon. The recent
four-quarter-mean advantage also reverses over the longer sample. Do not select
only on the recent period. RMSE and signed bias are retained in `summary.csv`.

## Uncertainty assessed separately

Analytical 90% bands use the same filtered distribution as the point. Separate
signed-residual 90% bands use at most twelve earlier released quarters at the
same selected horizon, requiring eight finite prior errors. They add the 5th
and 95th empirical error quantiles to the current point. No current-target,
same-day-release or future outcome can enter the calibration pool. Model and
baseline residual bands use a common scoring cohort after warmup; analytical
comparisons use those same dates. Width and interval score accompany coverage.

At the later horizon since 2023, both default and one-factor analytical bands
cover 100% of 14 outcomes, but mean width increases from 9.38 to 10.63 percentage
points with the simpler model. Signed-residual coverage decreases from 100% to
92.9%, while width rises from 10.29 to 10.94 and interval score worsens from
10.29 to 11.74. Since 2025, signed-residual coverage drops from 100% to 83.3% for
the simpler model on six quarters. At the earlier horizon, signed-residual
coverage is 85.7% for both since 2023, with scores 12.93 versus 12.62.

Pandemic errors remain in trailing calibration history and can produce very
wide bands well after the shock. Analytical bands omit explicit parameter and
revision uncertainty; historical residuals reflect combined realized error but
do not isolate those sources or guarantee conditional coverage. These are
Kalman-level comparisons, not the emailed pooled OOS headline interval.

## Quarterly backtest boundary repair

The older quarterly backtest trained Kalman monthly inputs only through the
quarter-start label, omitting the last two months of the final training quarter.
It now includes that quarter's end. Its point and sampling calls explicitly
receive the same inference panel and target quarter. The current Kalman class
already reuses the last prediction distribution when sampling without inputs,
so this is explicit caller hardening, not evidence that every old sample call
necessarily drew from training state. The backtest's original evaluation-time
information set is otherwise retained; it is still a revised-data quarterly
experiment and is not relabeled as release-vintage evidence. Its old metrics and
calibration store were not regenerated or promoted.

## Limits and follow-through

This is a reused development grid and a Kalman component screen. It deliberately
does not splice stale bridge/factor forecasts into a purported current headline
ensemble. Two fixed horizons do not reproduce all production target/emission
dates, early-quarter behavior, intraday data timing or historical cache incidents.
First-release labels inherit the earlier replay's archive limitations. The recent
sample is only fourteen quarters (six since 2025); no independent holdout is claimed.

Item 31 tracks current-headline/cadence replay of these candidates with updated
bridge/factor/HF inputs, compatible ensemble weights and separate uncertainty
validation before any promotion. Items 24 and 26 retain prospective calibration
and HF integration work. Parameter/revision uncertainty and robust calibration
windows remain explicit requirements in that follow-through.

Evidence is saved under `results/backtest/gdp_kalman_validation/`: predictions,
intervals, paired summaries, source hashes, coverage and fit receipts. Tests
cover fixed-grid selection, quarter boundaries, missing-calendar baselines,
release-causal calibration, error signs and sampling panel/target forwarding.

Full repository verification: **817 tests passed**, with 14 existing dependency
deprecation warnings. No production refit, email or deployment was performed.

## Item 31: headline integration screen (pre-registered 2026-09-30, before it ran)

Swap each Kalman candidate into the replayed production headline on item 21's 84
dates (42 quarters × 45/14 days), against first-release GDP, holding ensemble
weights fixed: headline moves by the Kalman weight times the Kalman change. The
candidate **replaces** the replay's Kalman forecast (lesson from #26).

Arms: `current` (replayed nowcast), `default_refit` (item 21's corrected default
Kalman; isolates its boundary/snapshot repairs), `one_factor` (candidate),
`blend25` (default with 25% four-quarter mean).

**Rule.** These dates selected the candidate in item 21, so a pass only justifies
prospective shadow collection, never promotion. `one_factor` passes when its
headline MAE is below `default_refit` at both horizons for all quarters and for
quarters excluding 2020-Q1–Q3, and not above it since 2023. Otherwise #31 closes
with the production Kalman specification unchanged. `blend25` is reported only.

### Result (run 2026-09-30): fails; production Kalman kept

`PYTHONPATH=src .venv/bin/python -m gdp.backtest.kalman_headline_effect`
(outputs in `results/backtest/gdp_kalman_validation/headline_effect/`).

| Headline MAE, pp | current | default_refit | one_factor | blend25 |
|---|---:|---:|---:|---:|
| All, 14 days | 2.582 | 2.581 | 2.624 | 2.642 |
| All, 45 days | 2.494 | 2.496 | 2.506 | 2.548 |
| Excluding 2020-Q1–Q3, 14 days | 1.474 | 1.474 | 1.465 | 1.480 |
| Excluding 2020-Q1–Q3, 45 days | 1.560 | 1.561 | 1.507 | 1.550 |
| Since 2023, 14 days | 1.286 | 1.286 | 1.257 | 1.234 |
| Since 2023, 45 days | 1.371 | 1.369 | 1.264 | 1.301 |

The one-factor candidate helps outside the shock and since 2023 but is worse over
all quarters at both horizons, so the pre-registered rule fails. Item 21's
default repairs have no material headline effect (≤0.002 pp). Item 31 is closed
with the production Kalman specification unchanged; no shadow capture is built.
