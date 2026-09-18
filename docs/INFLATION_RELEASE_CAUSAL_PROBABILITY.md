# Inflation release-causal probability validation — item 28

Local implementation and evaluation, 2026-09-18. No deployment, live refit,
data refresh or calibration promotion occurred, and no production model,
probability floor, reported forecast or interval was changed.

## Why the legacy screen could not answer the question

`docs/INFLATION_PROBABILITY_VALIDATION.md` reused the revised-data
`walkforward_results.csv`, where `train_end` is a *target-clock* proxy: an error
was treated as trainable from the month after its target month, regardless of
when the print was actually published. It also scored revised actuals and
revised predictor levels. Item #36/#37 (core definition, basket accounting) are
now repaired, so this item rebuilds the evidence on released data end to end.

## What was added

| Module | Role |
|---|---|
| `src/inflation/data/vintage_fetch.py` | Archives ALFRED release events for every configured inflation series into `data/processed/inflation_vintages/`, with the shared paginated client and hash-bound receipts from item #23. Never fetches implicitly. |
| `src/inflation/data/released_panel.py` | Rebuilds the monthly predictor panel as of a cutoff from release events, reconstructs first-release CPI headline/core YoY with publication timestamps, and derives residual-item realizations from first-release levels using the production identity. |
| `src/inflation/backtest/release_causal_probability.py` | Replays both panels at the production refit cadence, fits calibration only on strictly released error pairs, and evaluates the per-threshold Brier gate, interval coverage and persistence baselines. |
| `shared/vintage.py` | `asof_series` moved here; `fed/data.py` now re-exports it (single shared implementation). |

Three smaller corrections come from the item's audit extension:

* the near-term daily report no longer prints `vs Cleveland Fed 1Y` — that
  series is a twelve-month-ahead expectation and was compared against a
  one-month-ahead nowcast. The 5Y TIPS breakeven row stays, labelled as a market
  level rather than a forecast;
* `monthly_update.compute_oos_accuracy` now benchmarks against a genuinely
  matching one-month-ahead persistence forecast instead of the twelve-month
  Cleveland series (reported as `1M persistence MAE` / `Beat rate vs 1M pers`);
* per-item persistence baselines are part of the replay evidence itself.

`release_signal.py` still uses Cleveland levels in its legacy directional
statistics. That script is not part of the runner pipeline or the near-term
scorecards, so it was left unchanged and is listed as follow-on work.

## Method

**Availability.** ALFRED stamps each vintage with a release *date*. A value
published on day *r* is therefore treated as available only from the following
New York day, and only for reference months before that day. Where the verified
BLS schedule carries a timezone-aware publication time for the same reference
month (20 months here), that exact timestamp is used and ordering is strict. The
predictor panel contains only values that passed this test; unreleased months
are absent rather than back-filled.

**Archived series.** All 36 configured series were archived and every cache is
`verified` (36/36, no legacy or missing entries). The earliest ALFRED vintage is
2008-02 for headline/core, 2011-04 for most item series and daily fuel prices,
and 2014-12 for natural gas, so as-of reconstruction is only meaningful from
~2011 (2015 for every daily predictor) onward. Both panels start later.

**Targets.** 448 headline/core reference months were reconstructed, of which
422 are `certified_first_release`. The only uncertified rows are 26 (13 months ×
2 series): the twelve 2008 months, which have no 2007 base in the archive, and
October 2025, whose index level BLS never published. Those 26 also have no
first-release value at all. Missingness is preserved, never interpolated.

**Panels.** Two panels are reported, and they are not interchangeable.

| Panel | Policy | Cadence | Window | Rows |
|---|---|---|---|---|
| `production_frozen` | config `live_training` (frozen December 2022 coefficients, refit on the latest vintage of that window) | 15th of each month | 2023-01 → 2026-08 | 44 (29 scored) |
| `causal_expanding` | expanding refit strictly before each cadence date | 15th of each month | 2019-01 → 2026-08 | 92 (77 scored) |

The frozen panel mirrors what production emits; the expanding panel exists only
to cover rare-event periods, because the post-cutoff window is one-sided at low
thresholds. Horizon is the production convention (months from the last
first-release CPI available on that date, clamped to 1–3). Rows before twelve
released errors are not scored, matching the production probability floor.

Forecasts carry the `policy_id` and per-item `model_version` returned by
`fit_with_policy`, so every row is model/config stamped. Errors are pooled only
within one policy/implementation identity (one `policy_id` per panel, spanning
12 and 92 distinct refit bundle versions). That pooling is deliberate — the frozen policy
re-trains on later vintages of the same window at every refit, exactly as
production does — and it is recorded in the report rather than assumed.

**Calibration.** For each forecast, the visible error set contains only errors
whose own first release was published before the forecast date; isotonic pairs
additionally require an earlier target month. The legacy screen's `date <=
known_time` visibility is not used anywhere. Intervals are split-conformal
rank intervals over the same released errors with the production volume scale.

**Gate.** Unchanged in substance from the existing Phase-1 gate: per-threshold
Brier must not exceed the in-sample bootstrap baseline ("before" = the system
the calibrator replaces) on one common finite cohort, and 90%/80% coverage must
stay inside [80%, 98%] / [68%, 92%]. Two additions follow the item's warnings:
a threshold with no events *or* no nonevents cannot establish tail reliability
(`rare_event_evidence`), and a near-zero mean probability inside such a window
fails closed rather than being promoted.

## Evidence

### Per-threshold Brier (headline, one finite common cohort per threshold)

`production_frozen` — 29 scored rows, 2024-01 → 2026-08:

| Threshold | Events | Bootstrap | Isotonic (release-causal) | 50/50 blend | Prior frequency | Verdict |
|---|---:|---:|---:|---:|---:|---|
| >2.00 | 29 | 0.03520 | **0.01919** | 0.02284 | 0.00000 | pass |
| >2.25 | 29 | 0.05994 | 0.09668 | 0.07408 | 0.00000 | **fail** |
| >2.50 | 23 | 0.09454 | 0.13649 | 0.10975 | 0.18120 | **fail** |
| >2.75 | 17 | 0.06721 | 0.12046 | 0.08681 | 0.31489 | **fail** |
| >3.00 | 11 | 0.06302 | 0.11131 | 0.07723 | 0.37432 | **fail** |
| >3.50 | 2 | 0.04846 | **0.04352** | 0.04562 | 0.14289 | pass |
| >4.00 | 1 | 0.02461 | **0.02099** | 0.02248 | 0.07715 | pass |

`causal_expanding` — 77 scored rows, 2019-01 → 2026-08:

| Threshold | Events | Nonevents | Bootstrap | Isotonic | 50/50 blend | Prior frequency | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| >2.00 | 65 | 12 | 0.01445 | **0.00488** | 0.00812 | 0.18242 | pass |
| >2.25 | 65 | 12 | 0.03124 | **0.01831** | 0.02357 | 0.21331 | pass |
| >2.50 | 57 | 20 | 0.04613 | 0.05388 | 0.04936 | 0.26727 | **fail** |
| >2.75 | 50 | 27 | 0.02607 | 0.03165 | 0.02816 | 0.29892 | **fail** |
| >3.00 | 44 | 33 | 0.02387 | 0.02727 | 0.02478 | 0.30320 | **fail** |
| >3.50 | 30 | 47 | 0.04357 | **0.03815** | 0.04018 | 0.25980 | pass |
| >4.00 | 27 | 50 | 0.02112 | **0.01583** | 0.01804 | 0.24648 | pass |

Release-causal calibrated probabilities beat the in-sample bootstrap at the
tail thresholds (>3.5, >4.0) in both panels and at >2.0/>2.25 in the expanding
panel, but lose at 2.5–3.0 in both. The 50/50 blend never rescues all of them.
**No policy passes every threshold, so nothing is promoted** — the same verdict
as item #19, now on released data rather than a target-clock proxy.

One mechanism matters for reading the table: `IsotonicLayer` needs 60 finite
pairs, so on the production panel the isotonic layer is the identity for 100% of
scored rows and "isotonic" reduces to the floored raw t-blend. It is active for
only 22% of rows in the expanding panel (78 pairs at the end). In other words,
the current calibration algorithm cannot yet be fit at production cadence from
released evidence alone — a finding in itself.

### Interval coverage (evaluated separately, never waived by the Brier result)

| Panel | Series | 90% release-causal | 90% bootstrap | 80% release-causal | 80% bootstrap |
|---|---|---:|---:|---:|---:|
| production_frozen | headline | 0.774 (fails) | 0.871 | 0.677 (fails) | 0.742 |
| production_frozen | core | 0.774 (fails) | 0.903 | 0.742 | 0.871 |
| causal_expanding | headline | 0.785 (fails) | 0.696 (fails) | 0.734 | 0.557 (fails) |
| causal_expanding | core | 0.772 (fails) | 0.734 (fails) | 0.709 | 0.658 (fails) |

Release-causal conformal intervals under-cover at 90% in every panel/series
combination and are *wider* than the bootstrap bands that cover better — the
released-error distribution is skewed relative to the recent forecast origin, so
width alone does not buy coverage. Interval evidence therefore fails
independently of the probability gate.

### Point accuracy and persistence baselines

| Panel | Model MAE | Headline persistence | Item persistence | Model bias |
|---|---:|---:|---:|---:|
| production_frozen (n=31) | **0.167 pp** | 0.251 pp | 0.255 pp | −0.059 pp |
| causal_expanding (n=79) | **0.218 pp** | 0.350 pp | 0.340 pp | +0.008 pp |

Per-item, the 17-item model beats carry-forward persistence for 10 of 17 items
covering 69.4% of headline weight in the production panel (oer, rent, energy,
other_core_goods, medical_services, education_comm, used_vehicles, apparel,
other_shelter, airfares) and for 6 of 17 (53.2% of weight) in the expanding
panel. The largest single item, OER (weight 0.268), improves 0.162 → 0.086 pp.
Items that lose — food at home, food away, transport services, recreation
services, new vehicles, other services at some horizons — are the ones that
carry the headline gap when persistence already tracks them.

## What this evidence does not establish

* **Not a promotion gate pass.** Brier fails at 2.5–3.0, 90% coverage fails
  everywhere, and the production panel cannot speak to >2.0/>2.25 tails (29/29
  events). Nothing was promoted.
* **Monthly cadence only.** The intra-month daily-refresh nowcast (energy,
  airfares, transport services) uses high-frequency caches with no release
  vintages. This validation covers the refit-day emission path; the weekday grid
  and the daily refresh remain unvalidated (item #34 territory).
* **Manheim cannot be replayed.** The used-vehicle index ships as a master
  spreadsheet with no retrieval vintages, so `used_vehicles` falls back to its
  configured AR(1) fit on every replayed date. Production uses the (latest) file.
* **One development panel, not an untouched holdout.** Both panels are
  release-causal and expanding, but no period was withheld from evaluation, and
  the same window informs every later row. The expanding panel's >3.5/>4.0 tail
  evidence rests on 30 and 27 event months out of 77 scored targets; the
  production panel's rests on 2 and 1.
* **No live evidence yet.** `data/processed/observed_calibration_errors.json`
  (#24) contains zero observed receipts locally, and the vintage archive is
  gitignored, so CI cannot rebuild this screen without an explicit fetch step.
* **Residual items use the production identity on first-release levels.** Their
  realization is a reconstruction, not a published series; direct items agree
  with that reconstruction to within 0.077 pp worst case.
* **Recalibration thresholds and pooling are untested policies.** Whether 60
  isotonic pairs should be relaxed, and whether refits of the same policy are
  interchangeable for live calibration, are open questions, not established
  results.

## Reproduce

```bash
# 1. archive release vintages (needs FRED_API_KEY and network; ~5 s for 36 series)
PYTHONPATH=src .venv/bin/python -m inflation.data.vintage_fetch --end 2026-09-18

# 2. replay + gate (~70 s)
PYTHONPATH=src .venv/bin/python -m inflation.backtest.release_causal_probability

# focused tests
PYTHONPATH=src .venv/bin/python -m pytest tests/inflation/test_release_causal_probability.py \
  tests/inflation/test_vintage_fetch.py tests/inflation/test_monthly_accuracy_benchmark.py -q
```

Artifacts land in `results/backtest/release_causal_probability/inflation/`:
`report.json` (gate verdicts, coverage audits, input hashes), `predictions_<panel>_<series>.csv`
(model/config stamps, release-causal probabilities, conformal bands),
`items_<panel>.csv` and `points_<panel>.csv`.

Full suite after the change: 924 passed (908 before + 16 new).

## Follow-on

Item #44 owns the remaining promotion work: archive intra-month daily predictor
vintages, replay the weekday emission grid, revisit the isotonic activation
threshold and compatibility/pooling policy, adopt the archive refresh in CI, and
accumulate genuine observed receipts before any probability or interval policy
is promoted.
