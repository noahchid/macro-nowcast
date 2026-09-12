# GDP bridge validation repair

Completed locally on 2026-09-11. No production deployment, model refit, or email.

## Findings and changes

The reported 348/348 missing bridge forecasts came from the **scored** trajectory.
Its underlying trajectory already had 348/348 finite bridge forecasts. These two
saved artifacts were inconsistent; they were not evidence that the current
bridge model could never forecast. The exact code/input version that originally
produced the missing values is not recorded, so its cause cannot be reconstructed
with certainty.

Rebuilding exposed additional replay defects:

- The panel joined target-quarter GDP/component outcomes before their release.
  It now retains prior-quarter targets while blanking the target quarter and later.
- Bridge skill weights were updated using forecasts from the full quarterly
  cache, including future rows. All model errors now come from the last forecasts
  actually emitted on the masked replay grid, including applied HF adjustments.
- The engine used the reference date's calendar quarter for HF adjustments even
  when forecasting the prior quarter. An explicit target-quarter argument fixes
  replay behavior; ordinary daily calls retain their existing default.
- Delayed releases could lose replay dates once monthly data moved into the next
  quarter. Predictor rows are now capped to the target quarter, so the replay
  continues to its advance release date. Four dates were recovered for 2025 Q3.
- Exceptions previously disappeared and nonfinite ensemble rows were omitted.
  Exceptions now stop the replay with quarter/date context; nonfinite forecast
  rows remain visible. Each row records component availability and model weights.

The scored-file refresh copies fresh model columns and reuses only dated benchmark
values. It rejects duplicate keys and mismatched advance outcomes. Unmatched dates
fail by default; an explicit flag retains them with unavailable benchmark values.
Trajectory and scoring manifests contain source hashes to make artifact lineage
checkable. Both canonical local validation CSVs have been replaced; their original
versions are preserved under `results/backtest/gdp_bridge_validation/saved_*.csv`.

## Paired results

The baseline is code at `3e86b8c`. Both replays used the same local GDP input
snapshot, 2016 Q1 onward, seven-day reference steps, 30-day monthly and two-day
daily publication lags, HF adjustments enabled, and 200 bootstrap draws. The
baseline has 357 dates; the repair has 361. All seven bridge components are
available on **361/361** repaired dates. The ensemble is finite on every date;
Kalman is unavailable on 57 dates, recorded for follow-up in item #10.

Results below use the 330 matching dates outside 2020 Q1–Q3. Units are percentage
points of annualized quarterly GDP growth; bias is forecast minus advance actual.

| Metric | Baseline | Repaired |
| --- | ---: | ---: |
| Ensemble MAE | 1.447 | 1.456 |
| Ensemble RMSE | 2.087 | 2.078 |
| Ensemble bias | +0.270 | +0.026 |
| Bridge MAE | 2.248 | 2.345 |
| Bridge RMSE | 3.194 | 3.626 |
| Bridge bias | +0.970 | +0.517 |

Since 2023, on 118 matching dates, ensemble MAE falls from 1.479 to 1.211 and
bridge MAE from 2.788 to 2.305. Including COVID, on all 357 matching dates,
ensemble MAE rises from 2.472 to 2.541 and RMSE from 5.358 to 5.489. These are
validation corrections, not evidence of a uniform accuracy gain.

On the same 330 non-COVID dates, raw bootstrap interval coverage moves from
95.2% to 97.6%, with mean width increasing from 9.30 to 9.70 points. Conditional
coverage moves from 95.8% to 96.4%, with width increasing from 8.93 to 9.49.
These intervals remain broad relative to the 90% target. Calibration code was
not changed; this is not a claim of validated live uncertainty calibration.

Cached GDPNow comparisons cover 310 non-COVID dates with finite benchmarks:
our MAE is 1.456, GDPNow 1.016, and AR(1) 1.959. The new scored file retains all
361 forecast dates. Thirteen dates have no matching cached benchmark row: four
recovered 2025 Q3 dates and nine 2026 Q1 dates. Older cached rows may also have
unavailable GDPNow values; those are excluded from paired benchmark scoring.
No new network data was needed for this work.

## Limits and follow-up

The replay still uses revised predictor/component histories and approximate
publication lags. It is **not a historical-vintage validation**. Prior-quarter
release timing during fitting and weighting needs explicit treatment under #4.
Repeated forecasts within a quarter are correlated; row counts are not counts
of independent economic outcomes.

The GDP bridge also has latest-nonmissing quarterly lag selection, and Kalman
monthly training stops at the prior quarter's start while the factor model uses
quarterly averages. These deserve a separate alignment investigation (#10).
Restating history with today's fitted bundle also must not be labeled as an
original historical forecast (#4). Existing priorities remain in place.

## Evidence and reproduction

Saved review artifacts: [summary](gdp-validation/bridge_summary.json),
[baseline predictions](gdp-validation/bridge_baseline.csv),
[repaired predictions](gdp-validation/bridge_repaired.csv),
[scored predictions](gdp-validation/bridge_scored.csv), and
[input manifest](gdp-validation/bridge_repaired.manifest.json).
Raw input snapshots are local under
`results/backtest/gdp_bridge_validation/inputs/`; they are not committed.

With the matching input snapshot in `data/processed`:

```sh
PYTHONPATH=src .venv/bin/python -m gdp.backtest.nowcast_trajectory --start 2016-01-01 --n-boot 200 --out gdp_bridge_validation/repaired.csv
PYTHONPATH=src .venv/bin/python -m gdp.backtest.gdpnow_benchmark --traj gdp_bridge_validation/repaired.csv --cached-benchmarks gdp_bridge_validation/saved_scored.csv --allow-missing-benchmarks --out gdp_bridge_validation/scored.csv
PYTHONPATH=src .venv/bin/python -m gdp.backtest.bridge_validation_report
```

The report additionally needs the preserved baseline and original saved files.
Tests cover target masking, emitted-forecast weights, retained missing output,
target-quarter HF selection, invalid replay steps, benchmark freshness, duplicate
keys, outcome mismatches, and explicitly unavailable benchmark dates.
The full suite passes: **406 tests**, with 14 dependency deprecation warnings.
Compilation, whitespace checks, and artifact/source fingerprint checks pass.
