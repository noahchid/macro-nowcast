# Three-way Fed decision monitor

The daily combined report contains **three meters for the same next scheduled
FOMC decision**. The headline model uses observed data; nowcasts have no effect
on that meter. All three meters headline the **same two outcomes**: the two most
likely on average across the available views, in cut–hold–hike order (e.g. "Hold
29% · Hike 70%" beside "Hold 82% · Hike 18%"), with the third beneath. When the
observed-data model and the market favor different outcomes, the report adds one
line saying so. The views are deliberately not calibrated to each other: the
model is an independent research reading and the gap is the signal. The
needle shows the cut↔hike balance `100 × (P(hike) + ½ P(hold))`, labelled CUT /
HOLD / HIKE rather than 0–100, because that balance is not a probability: a 70%
hike / 30% hold split sits at 85. Records still store it as `score`.

| Meter | Construction | Status |
|---|---|---|
| Observed data | Regularized multinomial policy model, fitted to historical decisions | Research |
| With nowcasts | Exact same fitted model with matching nowcast inputs substituted | Experimental, prospective validation |
| Market pricing | Next-meeting probabilities estimated from dated CME fed funds settlements | Independent benchmark, not an official FedWatch quote |

The release model (v3) uses robust scaling to limit distortion from pandemic
outliers. One-day accuracy is 79.0%, versus 75.6% for always hold; Brier is
0.292 versus 0.416 for historical frequencies. Cut recall remains 2/9. It is
a research monitor, not an established reliable decision forecaster.
Full dated results: `results/backtest/fed_validation.md` and `.json`.

## Model construction

`fed/model.py` contains the shared transformations and model. It uses fixed
L2 regularization (`C=0.1`), training-only median imputation and robust scaling,
and 3% smoothing toward training-period outcome frequencies. The scaler centers on training medians, divides by training IQR/1.349,
and clips transformed values to ±5 in both fitting and inference. Zero-IQR
features use unit scale. This avoids pandemic outliers compressing ordinary
labor changes. The preprocessing choice followed historical diagnostics: the
reported results are development evidence, not an untouched holdout. No separate
probability calibration layer or class reweighting is applied.

Features are core PCE and core CPI YoY, three-month unemployment change,
three-month average payroll growth, four-week claims trend, real GDP QoQ SAAR,
policy rate less core PCE, 90-day policy momentum, five-year TIPS breakeven and
its one-month change, two-year Treasury yield less policy rate, Baa/Treasury
spread, and days until the meeting. Raw TIPS prices are not used: breakevens
also reflect liquidity and risk premiums, not just expected inflation.

The nowcast version substitutes core CPI YoY, GDP SAAR, unemployment and
payroll estimates. PCE and market variables remain observed. Labor changes
use the nowcast target month's reference periods; old target periods are
excluded. Missing nowcasts leave the corresponding observed feature intact.
If all nowcasts are unavailable, the second meter explicitly says unavailable,
rather than presenting the observed forecast as an independent result.

Artifacts are portable JSON (`data/processed/fed_model.json`), recording the
feature schema, transformation parameters, classes, coefficients, fit date,
training-data hash and validation metrics. No sibling repository is required.

## Data reuse and freshness

Live inference reuses inflation/labor monthly frames, GDP quarterly history,
weekly claims, inflation high-frequency TIPS data, and current-run nowcasts.
The existing labor HF fetch adds **DFEDTARU, DFF, DGS2 and BAA10Y**; other
macro series already exist in the pipeline. The one-time training build needs
historical release vintages, which the original caches do not retain. These
are cached in `data/processed/fed_vintages/` and can also supply a fresher
observed value than an older production cache, without another fetch.

Required inflation/unemployment series must be no more than 100 days from
the observation period; daily target rates seven days. Optional GDP is limited
to 180 days, weekly claims 21 days, and daily markets seven days. Missing
optional features use training-only medians and generate visible warnings.
Sources, observation periods, model identity, inputs and odds are saved with
each forecast. `--no-fetch` never refreshes market quotes.

## Market meter

The `cme-fedwatch` package supplies CME settlement transport only. We validate
the returned **tradeDate** and calculate the next-meeting estimate ourselves.
The current-month contract's implied average EFFR is split into days through
decision day and days after it, assuming the change takes effect the next day.
For meetings within three days of month end, a following-month contract can
be used only if that month has no scheduled meeting.

The inferred change is interpolated between adjacent 25bp outcomes, then
aggregated into cut/hold/hike. This assumes a stable EFFR/target spread and no
intermeeting action; a futures mean does not uniquely identify a distribution.
The report labels the source and settlement date and does **not** claim these
are official CME FedWatch probabilities. These assumptions are based on the
[CME methodology](https://www.cmegroup.com/articles/2023/understanding-the-cme-group-fedwatch-tool-methodology.html).

Quotes must predate the run date and be at most five calendar days old. Quotes
cannot cross a Fed decision or a subsequently observed target change. Missing,
invalid, stale or insufficient quotes produce an unavailable meter, never a
replacement with model odds. Transport has a 45-second subprocess timeout.
Raw dated settlements are cached in `fed_market_quotes/`.

## Historical and live testing

```bash
# First build: fetch vintage history, run walk-forward tests, fit JSON model
PYTHONPATH=src python3 -m fed.backtest
# Refresh vintages and refit after new decisions / roughly monthly
PYTHONPATH=src python3 -m fed.backtest --if-needed
# Force historical source refresh
PYTHONPATH=src python3 -m fed.backtest --refresh
python3 -m pytest tests/shared/test_fed_monitor.py -q
```

Scheduled meetings come from official Fed historical pages (2004–2020) and
the current calendar (2021 onward). Emergency, notation-vote and cancelled
meetings are excluded. The model includes effective-dated target-rate history
before the target-range era. Macroeconomic and available market vintages must
have been released **strictly before** the forecast date; same-day releases
are excluded because FRED vintage dates lack intraday timestamps. Historical
policy settings use effective dates rather than the later date FRED added
the series. Missing early market-vintage coverage is not backfilled with
future observations. These are limitations on the vintage coverage, not a
claim that all input data were first published by FRED on their recorded dates.

The expanding-window evaluation starts after 60 meetings and tests one-,
seven- and thirty-day leads. A training label must be known before each test
cutoff. All rows for the test meeting are excluded from training. Each training
meeting carries equal total weight across its lead-time rows. Scaling, clipping and
imputation use training rows only. Test leads are not independent
meetings and must not be pooled as a larger sample. Benchmarks are smoothed
historical outcome frequencies and an almost-certain hold prediction.

For the earlier v2 baseline, on 2026-09-07 the build covered 179 meetings (2004–July 2026), with 119 tested
meetings (August 2011–July 2026). One-day accuracy was 75.6%, matching always
hold. One-day Brier was 0.340 versus 0.416 for the frequency benchmark; lower
is better. Cut recall was only 1/9, hike recall 10/20 and hold recall 79/90.
The model remains research status. This is initial diagnostic evidence, not
an independent untouched future holdout or proof of reliable cut detection.

Historical nowcast CSVs lack immutable generation timestamps, and comparable
historical futures distributions have not been acquired. Neither receives a
fabricated historical score. `fed/evaluate.py` scores the **same saved record**
for all three versions at each meeting; missing any version excludes that
meeting from the paired comparison. It writes `fed_live_validation.json` with
accuracy, Brier, log loss and outcome recall. The first completed live test
will only exist after a meeting with all three pre-decision records and an
observed outcome.

## Decision-day behavior, email and persistence

Dates use America/New_York. Through decision day the meters target that same
meeting; from 2pm onward they freeze the last pre-announcement comparison.
The following day targets the next meeting and displays all three postmortems.
Actuals require a recent pre-decision and post-decision daily target observation;
an absent observation is pending, never an assumed hold. Postmortems remain
visible for seven days to allow publication delays. Individual reviews use each
version's last available pre-decision forecast and print its timestamp; the
formal paired evaluation requires one common timestamp for all three.

Only genuine same-day executions enter `fed_decision_history.json`. Historical
reruns are excluded, and an artifact trained after a replay cutoff is rejected.
Reruns preserve the prior-day comparison baseline. Model refits, meeting and
nowcast target rollovers are identified explicitly; commentary reports measured
changes without inventing release surprises or causal attribution.

`{date}_fed_gauge.png` contains all three meters. The browser report uses a
relative image path, while `{date}_macro_nowcast_email.html` uses a CID matching
the PNG attachment basename. Scores, odds, commentary and reviews remain
readable with images blocked and in the plain-text report.

CI builds/refits the model as needed, non-fatally, before the daily runner.
The fitted artifact and source data live in the shared Actions cache. CI
persists the live forecast history in git and restores that committed history
over older cached copies. A failure leaves an unavailable view/error banner
while preserving the normal combined email. Local testing does not send mail
or deploy the changes.

### Earlier v2 robustness testing (2026-09-10)

Run `python -m fed.robustness` after walk-forward validation. This reads the
saved predictions without refitting or tuning. It reports annual and outcome
performance plus paired moving-block bootstrap Brier differences against the
historical-frequency prior, separately for 1-, 7-, and 30-day leads. Blocks of
4, 8, and 16 consecutive meetings test sensitivity to serial dependence;
forecast/outcome coverage must match exactly and duplicate pairs are rejected.

Across 119 one-day forecasts, observed-minus-prior Brier is -0.076 (lower is
better), but the 8-meeting block 95% interval is [-0.230, 0.066]. Thus the mean
improvement is not conclusive under this dependence-aware check. Cut recall is
1/9, hike recall 10/20, hold recall 79/90. Annual accuracy ranges from 37.5% to
100%, with small yearly samples. Research status remains appropriate. Saved
results: `results/backtest/fed_robustness.{json,md}`. Nowcast/market comparisons
remain prospective; no synthetic historical three-way scores are reported.


## V3 release decision and reproducible comparisons

`python -m fed.experiments` reproduces three one-day development candidates
using identical pre-forecast training rows. V2 standard scaling: 75.6% accuracy,
0.340 Brier, 1/9 cut recall. V3 robust scaling: 79.0%, 0.292, 2/9. Robust scaling
with balanced class weights: 71.4%, 0.410, 7/9. The balanced candidate was rejected:
it improves cut recall by creating many more false directional calls (hold recall
falls from 88.9% to 67.8%) and worsens probability scores.

V3 also improves seven-day Brier from 0.313 to 0.265 and thirty-day Brier from
0.292 to 0.268. Its one-day Brier difference against historical frequencies is
-0.124; the eight-meeting-block 95% interval is [-0.266, -0.009], but the
sixteen-meeting-block interval includes zero. This remains regime-sensitive
historical evidence, especially with only nine test cuts. No live three-way
performance claim is made before prospective decisions resolve.

The reviewed JSON fit is committed at `artifacts/fed_model.json`; the cadence
command seeds an absent/older-version cache from it and preserves newer fits.
Thus the first production email does not depend on downloading the full vintage
archive. Scheduled refreshes still fetch vintage history when due. The reviewed
validation tables and individual predictions are in `docs/fed-validation/`.
