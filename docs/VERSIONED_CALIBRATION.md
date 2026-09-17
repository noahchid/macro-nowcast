# Versioned calibration and emission-grid audit — item 24

Local implementation and evaluation, 2026-09-16. No deployment, live refit,
data refresh, email send or calibration-policy promotion occurred.

## Changes

Successful GDP quarterly, labor monthly/weekly/recovery and inflation monthly
fits now write immutable, timestamped model-version receipts after saving the
bundle. Receipts preserve the actual serialized bundle (including embedded
calibrators and GDP conditional-scale parameters), code identity and actual
wall-clock availability. They never use the training cutoff as availability.
Labor receipts distinguish weekly claims fits, daily claims recovery and monthly
fits; monthly receipts explicitly say whether the claims fit succeeded.

New GDP/labor forecast receipts carry a compatibility ID over the captured model,
calibration stores, configuration and source-code hashes. Older receipts remain
unversioned. This is a conservative exact-state grouping: it does not assume
that errors from different refits or calibrators are interchangeable. Existing
runtime receipts also retain payroll learning state; GDP now records the exact
conditional state used. Captured hashes do not retroactively prove historical
fit availability or validate a legacy calibrator's training data.

Operational monitoring automatically pairs observed, versioned GDP/payroll/
unemployment/claims forecasts with cached first-release outcomes. The separate
`observed_calibration_errors.json` ledger stores signed actual-minus-forecast
errors, original receipt identity, exact horizon, compatibility ID, outcome
source hashes/status and actual ingestion time. Repeated ingestion is idempotent;
changed first-release labels are reported as conflicts rather than overwritten.
One latest eligible forecast per target/day is selected; the calibration selector
also limits each exact version/horizon to one error per economic target period.

Date-only releases become available the following New York day and cannot score
same-day forecasts. If an explicit timezone-aware publication timestamp exists,
the pairing function enforces strict forecast-before-release ordering. Current
production cached outcomes supply dates only, so ingestion is conservative.
A selector additionally requires both outcome availability and ingestion to
strictly precede the requested calibration time. Imported/restated forecasts,
unversioned records, unavailable outcomes and nonfinite values stay excluded.

This ledger is **shadow evidence**. It does not append into old anonymous OOS
stores or change live intervals/probabilities. Source hashes identify the supplied
label; they do not independently certify old ALFRED cache completeness (#33).

GDP's disagreement EWMA now updates once per date. Same-day revisions recompute
from the previous day's frozen base, so repeated identical runs do not narrow or
widen the band again. Model changes, target-quarter rollover, undated legacy state
and incompatible/future state reset the base. Backdated runs neither read nor
mutate current state. This changes conditional-band behavior; the existing OOS
interval precedence remains intact. Calendar gaps still use one update per run
date rather than inventing unobserved daily inputs.

The daily workflow commits refit-version metadata, observed-error checkpoints and
dated GDP state, and includes them in the existing 90-day artifact upload. Latest
refit receipts and the ledger are also captured by operational snapshots. The
committed ledger/state checkpoint is restored over cached copies; interrupted
uncommitted ingestion can be reconstructed from forecast receipts, with a later
conservative ingestion timestamp. Remote retention remains the separate #14
follow-up; local receipts are not proof of durable remote storage.

## Full weekday grid

The audit enumerates every weekday from 2019-01-01 through 2026-08-31 at the
current workflow's 14:45 UTC schedule. Monthly labor uses the current month;
GDP uses the current quarter. Claims uses the next reference week after the last
released observation. It explicitly marks release-day claims target ambiguity
when only publication dates are available. This is a schedule audit, not a claim
about historical workflow uptime or historical emails.

| Target | Scheduled slots | Saved finite matching predictions |
|---|---:|---:|
| GDP | 2,000 | 103 |
| Payrolls | 2,000 | 259 |
| Unemployment | 2,000 | 259 |
| Claims | 2,000 | 408 |

There are 392 ambiguous claims release-day slots. No missing prediction was filled
or interpolated. The local checkout contains **zero observed forecast receipts**;
therefore no actual daily-email calibration coverage is established here.
Fixed-horizon research panels cannot substitute for the missing daily grid.

## GDP retrospective fitting versus released-history fitting

Using identical saved GDP component forecasts, the audit reconstructs two
policies: full-sample inverse-MSE weights/conditional scale, and weights/scale
fit only on outcomes released before each forecast date. Both retain revised
historical inputs and repeated observations of the same quarter. The second is
a timing counterfactual, not an observed-error policy. The full-sample scale uses
original trajectory nowcast errors as the quarterly caller does; the alternative
fits errors of the recombined historical points and requires eight released
quarters. Both use production weight normalization. Interval comparison uses
identical valid dates; probabilities were not evaluated or changed.

| Window | Retrospective MAE | Released-history MAE | Retrospective coverage | Released-history coverage |
|---|---:|---:|---:|---:|
| All (125 dates, 28 quarters) | 2.904 pp | 2.493 pp | 88.4% | 72.3% |
| Since 2023 (40 dates, 9 quarters) | 1.047 pp | 1.060 pp | 100.0% | 90.0% |
| 2020 (18 dates, 4 quarters) | 12.791 pp | 10.348 pp | 50.0% | 22.2% |

All-period coverage uses 112 paired dates; recent/stress coverage uses all listed
dates. Overall mean widths are 8.25 versus 4.51 pp and interval scores are 34.16
versus 37.87 (lower is better). Better point MAE does not justify narrower bands
with weak shock coverage. These raw-disagreement reconstructions also do not
establish coverage for live smoothed state or the overriding legacy OOS interval.
Full details, bias/RMSE, input hashes and exclusions are saved in
`results/backtest/versioned_calibration/`.

## Validation and remaining work

834 tests pass. Added tests cover same-day ordering, unavailable outcomes,
legacy/restated exclusion, rerun deduplication, version/horizon isolation,
ingestion availability, immutable refit bytes, automatic monitor ingestion,
EWMA reruns/rollover/backdated isolation, full-grid holes and future-outcome
perturbation of the causal GDP reconstruction. Focused workflow/archive checks
also pass after retention wiring changes.

Reproduce the read-only research evaluation with:

```
PYTHONPATH=src .venv/bin/python -m shared.emission_validation
```

Item 34 retains the unresolved promotion work: populate the complete daily
replay, reconstruct historical dated fit/calibrator versions only where evidence
exists, accumulate observed errors after deployment, and validate compatible
intervals and probabilities on untouched periods. Exact-version selection may
be too sparse; any pooling across refits requires an explicit tested compatibility
policy. No current state has been backdated to fill this gap.
