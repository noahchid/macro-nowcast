# Inflation calendar alignment — TODO #39

Implemented locally: calendar-month training features, dated recursive forecasts,
release-time CPI masking, current-month versus next-release labeling, and feature
provenance. The production basket stays at legacy 17; #42 is not promoted. No
production data, model bundle, calibration artifact, signal or email was written.

## Behavior

Training and fallback AR fits first align to a monthly calendar. A missing February
row cannot turn January into March's AR(1). YoY/MoM transforms use calendar months
without filling missing observations. Existing cached derived columns are not
rewritten; full derived-tail contracts remain #41.

Forecast AR features require their exact month. Recursive values carry month keys,
and each item bridges its own unpublished tail before joining the common forecast
path. Exogenous fallback values may come only from on or before the required
feature month, never a newer observation. Provenance identifies the required month,
source month and observed/recursive/carried/missing status. Daily predictor evidence
also records series and observation/reference dates. Bounded carry ages remain #41.

Daily forecasts keep the **current calendar month** as the default. The report also
names the **next unpublished CPI month**, its scheduled release date, and the point
forecast for it when available in the recursive path. The engine additionally
supports `target_mode='next_release'`. Example: before September 11 at 08:30 Eastern,
the September current-month forecast uses a forecast of August as its AR(1) input;
after publication, it uses August's actual only if that observation has been loaded.
A passed release date does not imply successful data ingestion.

The actual last-observed CPI month determines the recorded horizon. The daily
calibration call no longer silently clamps a long stale-data gap to three months;
unknown horizons and horizons beyond three retain the uncalibrated fallback.
Existing calibration errors are not rebuilt or certified by this task. Production
cadence, vintage errors and recursive uncertainty remain #38/#28/#40.

Saved monthly forecasts are used only for the exact requested month. The first row
of an unrelated forecast is no longer substituted. Timestamp-bearing runs normalize
the target to month start and retain one saved row per day while recording the
explicit as-of time. Daily observations beyond asof and CPI months known to be
unreleased are masked. Calendar masking is not a replacement for first-release
vintages: revised macro inputs, unknown historical publication dates and saved
model/forecast availability still require the archive work in #28.

History records `calendar_policy=calendar_paths_v1`, target mode, actual horizon,
last observed CPI, next unpublished month, dated forecast paths and feature
provenance. Target-month or policy changes reset daily news comparison instead of
being presented as economic news. Recaps exclude predictions at/after publication;
legacy date-only records from release day are conservatively excluded. Recaps retain
the feature-calendar policy of their final prediction.

## Release schedule repair

Three inconsistent CPI date dictionaries are replaced with one schedule in
`inflation.data.calendar`. Dates were checked against the
[BLS CPI release schedule](https://www.bls.gov/schedule/news_release/cpi.htm) on
September 17, 2026. It includes publication time and Eastern timezone/DST. Several
old dates were wrong (including February, May–August and November–December 2026
release dates). The unsupported January 2027 date was removed; unknown coverage
shows as unavailable/TBD instead of an invented date. This is a checked schedule
snapshot, not an automatic calendar updater. Follow-up #43 covers refresh automation
and the separately maintained PCE calendar.

## Paired evidence

The control is revision `538d50d`. The replay uses the same cached macro input,
configuration, monthly origins, bootstrap seed/count and 258 origin/target/horizon
rows. It uses revised data and expanding monthly refits, not live frozen training
or a historical as-of daily archive. It does not establish calibrated daily skill.

Recent MAE in percentage points (40 target months since 2023 per horizon):

| Horizon | Headline before → after | Core before → after |
| --- | ---: | ---: |
| 1 month | 0.302188 → 0.299072 | 0.112792 → 0.118572 |
| 2 months | 0.503524 → 0.511616 | 0.191961 → 0.212222 |
| 3 months | 0.662526 → 0.669782 | 0.282336 → 0.299148 |

These are small/mixed changes, not an overall accuracy improvement. The repair
removes incorrect date substitutions rather than selecting the best-scoring lag
behavior. All-period after-change one-month MAE is 0.326519 headline and 0.181605
core. Individual forecast rows and input/code hashes are saved.

A separate June cache stress test uses one saved model bundle and later cached data
on both sides of the verified June 10, 08:30 release. The repaired engine masks May
CPI before publication, builds a May forecast, and records horizon two for June;
at publication, the loaded May actual becomes eligible and June is horizon one.
The prior date-only engine returns the same headline/core on June 9–11 because it
uses latest data without the new asof restrictions. These are cache-masking tests,
not forecasts actually issued on those dates. Intraday and date-only controls are
saved separately because the old engine also retained time-of-day in its target key.

## Reproduction

```sh
mkdir -p /tmp/macro39-before
# Populate an isolated prior-code directory; does not change the working checkout.
git archive 538d50d src | tar -x -C /tmp/macro39-before
.venv/bin/python src/inflation/backtest/calendar_validation.py \
  --root "$PWD" --code-root /tmp/macro39-before --label before
.venv/bin/python src/inflation/backtest/calendar_validation.py \
  --root "$PWD" --code-root "$PWD" --label after
PYTHONPATH=src .venv/bin/pytest tests/inflation/test_calendar_paths.py -q
```

Artifacts: `results/backtest/inflation_calendar_v1/`. The replay never calls the
production backtest writer or daily-update entry point. Existing fitted bundles
remain loadable; inference uses the corrected calendar lookup. New fits record
`feature_calendar_policy`; older fit metadata remains explicitly legacy. Refit and
revalidate calibration before a deployment batch rather than relabeling old fits
or error histories as newly validated.

Validation: **889 tests passed**, with 29 existing warnings. Sixteen new cases cover
calendar gaps/duplicates, AR(3), backward-only exogenous carries, ragged tails,
release-time and timezone boundaries, delayed ingestion, exact-month saved
forecasts, fallback recursion, unknown schedule coverage, history persistence,
report labels, news rollover, pre-release-only recap selection and the default
current-instant asof clock.
