# Release-vintage and horizon scorecards

Implemented locally on 2026-09-11. This adds evaluation infrastructure and an
initial set of scorecards; it does not claim the models became more accurate.
No production deployment or email was performed.

## What is now measured

Each forecast has a target period, actual forecast date, model, provenance, and
separate first-release and latest-cached outcome values. Scorecards report MAE,
RMSE, bias, forecast availability, distinct target periods, and interval coverage
and width where intervals exist. Horizon buckets are 1–7, 8–21, 22–45, 46–75,
and more than 75 days before the observed first release. All-history, non-COVID,
and since-2023 samples are separate.

Unknown forecast dates, post-release forecasts, and same-day forecasts without
verified intraday timing remain visible but do not enter predictive scores.
The 174 legacy labor comparison rows have target dates but no proven historical
run dates; the adapter does not invent them. Multiple forecasts of one economic
period are correlated, so the output includes both row-weighted and
period-balanced MAE within each horizon.

Provenance categories are kept separate:

| Category | Meaning |
| --- | --- |
| `release_vintage_refit` | Configured labor model refit using historical inputs actually available before the cutoff |
| `release_vintage_baseline` | Labor AR1 or last-known baseline on the same vintage grid |
| `publication_lag_replay` | GDP model replay with release-date guards but revised historical inputs |
| `release_vintage_benchmark` | GDPNow from historical ALFRED releases strictly before the forecast date |
| `first_release_history_baseline` | GDP AR1 using released first-print outcome history |
| `observed_run` | A forecast actually emitted on its stated Eastern calendar date |
| `restated` / `imported` | Backdated computations or imported records, never presented as original historical predictions |

An outcome's latest cached revision is not its final value. Cache dates and
source hashes are retained. ALFRED records when values became available and were
revised; dates can reflect first FRED availability when an original release date
is unavailable. See [ALFRED help](https://alfred.stlouisfed.org/help) and
[real-time period definitions](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html).

## Initial near-release results

Since 2023, for forecasts 1–7 days before release:

| Target | Periods | First-release MAE | Latest-cached MAE |
| --- | ---: | ---: | ---: |
| GDP | 14 quarters | 1.064 pp | 1.312 pp |
| Payroll | 44 months | 96.819K jobs | 95.766K jobs |
| Unemployment | 43 months | 0.250 pp | 0.245 pp |

The outcome distinction affects diagnosis even when MAE is similar: payroll bias
is **−36.3K against first releases** and **+29.7K against latest cached outcomes**.
That changes the apparent direction of model bias. These are separate
experiments with different input policies and refit schedules, not a common
ranking of GDP versus labor or a direct accuracy comparison with items #1–#3.

The combined evidence contains 4,966 forecast rows and 4,661 finite first-release
scores. It retains 174 unknown-date legacy rows and 54 unverified release-day
rows outside predictive scoring, along with missing model/benchmark outputs.

## Labor replay

The existing Fed vintage caches supplied payroll, unemployment, and claims
history. Missing configured monthly predictor histories were fetched once and
cached. Payroll growth subtracts the prior month's level as known in the **same
release vintage**. Differencing each month's separate first-release levels would
mix inconsistent revisions. [BLS describes the monthly revision process here](https://www.bls.gov/web/empsit/cesnaicsrev.htm).

Configured payroll and unemployment models were refit at 28, 14, 7, and 1 days
before each release since 2023, with same-day information excluded. Payroll
produced 174/176 forecasts; unemployment 170/172. Four missing-feature forecasts
28 days before November/December 2025 releases remain explicit failures. No
synthetic October 2025 unemployment outcome was created when the cache lacked it.

There are also 2,224 dated vintage baseline forecasts across payroll,
unemployment, and claims. The configured claims model is not included: review
found its training four-week average includes the target week, while inference
uses preceding observations. Item #11 subsequently repaired this and added a
separate 609-release claims replay; see [claims results](CLAIMS_CAUSAL_TRAINING.md).
The older baseline artifacts here remain unchanged.

The monthly replay uses expanding refits at every cutoff, rather than reproducing
historical monthly production refit cadence. It excludes old revised-input
calibration. Existing daily-pipeline accuracy and calibrated uncertainty therefore
must not be inferred directly from this experiment; parity work is item #13.

## GDP replay and benchmark

Training targets, target lags, and weight updates now require the relevant
quarter's release date to precede the forecast day. Models refit when released
targets or the available monthly panel changes. Weight errors use the last
**pre-release** forecast, excluding release-day forecasts with unknown timing.
Kalman monthly training now ends at the released quarter's end, correcting the
previous quarter-start slice. The target-quarter protection from item #3 remains.

The refreshed GDP outcome table has 86 quarters, including 2026 Q2. The replay
has 370 dates across 42 quarters, with all seven bridge components available.
GDPNow's refreshed cache contains 830 release records through September 10.
Remaining unavailable benchmark values are retained rather than filled from
later vintages. GDPNow also uses the strict previous-day cutoff.

GDP still uses revised historical predictor/component values with approximate
publication lags. Complete input-vintage reconstruction is explicitly item #12;
these GDP scores are not labeled as true vintage-input validation. The corrected
release calendar generally makes the long-history score less flattering than
item #3, while recent results are similar. This is a correction to the evidence,
not a uniform improvement in the model.

Item #12 subsequently added a separate full input-vintage reconstruction on
this same grid, including explicit source gaps and a revised-value control.
See [GDP vintage results](GDP_INPUT_VINTAGES.md); the older artifacts described
above retain their original publication-lag provenance.

## Prospective archive

Daily GDP, payroll, unemployment, and claims emissions now create immutable
receipts with the original signal, UTC emission timestamp, model/input/config
hashes, code identity, and selected input/model snapshots. Reruns are preserved;
the scorecard selects the earliest recorded run for each day and provenance.
No historical receipts were fabricated to populate this release's scorecards.

Receipts persist in git. Deduplicated snapshot blobs use the pipeline cache and
90-day workflow artifacts; long-term blob retention is a separate item #14.
Permanent receipts retain the forecasts needed for scoring even if a snapshot
later expires. Hashes identify expired content but cannot reconstruct it.
See the [archive contract](../forecast_archive/README.md).

## Artifacts and operation

The reviewable [scorecard](release-validation/scorecard.md) and
[machine-readable table](release-validation/scorecard.csv) contain all model,
outcome, horizon and sample groups. [Forecast-level scores](release-validation/forecast_scores.csv)
retain missing forecasts and timing exclusions. [The manifest](release-validation/manifest.json)
records input hashes and consumed archive receipt IDs. Raw caches and model
snapshots are local ignored data; derived evidence is committed.

Reproduce labor input-vintage replay, reusing caches by default:

```sh
PYTHONPATH=src .venv/bin/python -m labor.backtest.release_vintage_replay --as-of 2026-09-11
```

Use `--refresh-vintages` deliberately to update the cached data basis. This
changes latest-revised outcomes and source hashes, so retain the previous
manifest and forecast outputs when making a comparison.

Reproduce GDP using the explicit first-release target snapshot:

```sh
PYTHONPATH=src .venv/bin/python -m gdp.backtest.nowcast_trajectory --start 2016-01-01 --n-boot 200 --advance-path results/backtest/release_scorecards/gdp_advance_refreshed.csv --out release_scorecards/gdp_trajectory.csv
PYTHONPATH=src .venv/bin/python -m gdp.backtest.gdpnow_benchmark --traj release_scorecards/gdp_trajectory.csv --advance-path results/backtest/release_scorecards/gdp_advance_refreshed.csv --out release_scorecards/gdp_scored.csv
PYTHONPATH=src .venv/bin/python -m shared.release_scorecard_report
```

The default report consumes the configured labor models and baselines, the GDP
scored replay, outcome tables, and any available immutable receipts. Optional
`--labor-forecasts` inputs can include the legacy adapter output; those rows stay
excluded when their forecast date is unknown. These commands build research
artifacts and do not overwrite a live model or send email.

Validation: **435 tests pass**, including release-boundary, same-vintage payroll,
source-cache, archive integrity, and scorecard exclusion tests. Compilation,
whitespace checks, and generated artifact hashes also pass.

Durable S3-compatible retention and checksum-verified recovery are implemented
locally under #14; activation still needs a destination and verified upload/recovery
drill. See [durable archive setup and limits](DURABLE_FORECAST_ARCHIVE.md).
