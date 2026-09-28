# Live inflation training and frozen evaluation — TODO #38

Live fitting and evaluation now have independent configuration, and frozen,
expanding, and rolling-window fits share an auditable implementation. **Retain the
December 2022 live cutoff for now.** Newer fitting slightly improves headline error
but worsens core; rolling windows do worse on core and the five-year window also
regresses during the shock period. No new training policy, basket or calibration
has been promoted or deployed.

## Infrastructure

`meta.live_training` and `meta.evaluation_training` are independent specifications.
Both currently select `policy: frozen`, `cutoff: 2022-12-01`; keeping the same values
is the outcome of the comparison, not a shared configuration dependency. Supported
alternatives are `policy: expanding` and `policy: rolling` with a calendar-month
window. Old configs retain their previous frozen-cutoff behavior.

The live refit chooses its observation origin from eligible CPI actuals after #39's
release-time masking. A frozen cutoff is clipped to that origin. Rolling fitting
keeps the pre-window predictor context needed for lags but restricts training rows
**and bootstrap residuals** to the requested window. A failed refit clears old
coefficients and residuals rather than retaining an apparently successful old fit.

Every item records requested bounds, actual first/last fitted observations, count
and training-data checksum. Policy IDs bind the specification, basket, active item
versions and calendar/core definitions. Item/bundle model versions additionally
bind actual fitting data and implementation hashes. Bundle metadata records the
selected policy and per-item bounds; emitted signals carry policy/model IDs. The
monthly report identifies the fit policy/cutoff and labels its historical fitted
value comparison as a conditional diagnostic rather than paired forecast evidence.

An isolated live-path dry run fit all 17 items. Their actual last training
observation was December 2022, matching the selected policy; the full receipt is
saved as `live_fit_receipt.json`. No production pickle or forecast was overwritten.

## Matched comparison

The replay uses the same cached revised macro data, corrected calendar semantics,
legacy 17-item basket, forecast origins and bootstrap seed/count for all policies.
There are **258 matched origin/target/horizon rows per policy**, across 88 monthly
origins from January 2019 through April 2026. Summaries include point bias/MAE/RMSE,
bootstrap coverage/width/interval score, item MAE/bias/fallback shares, and 2020–2021
stress results. Individual forecast and fit receipts are retained.

Recent MAE in percentage points, 40 target months since 2023 at each horizon:

| Policy | Headline 1m | Core 1m | Headline 2m | Core 2m | Headline 3m | Core 3m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen December 2022 | 0.3055 | **0.1155** | **0.5101** | **0.2064** | 0.6866 | **0.2789** |
| Expanding | 0.2991 | 0.1186 | 0.5116 | 0.2122 | **0.6698** | 0.2991 |
| Rolling 60 months | **0.2988** | 0.1324 | 0.5233 | 0.2122 | 0.6823 | 0.3088 |
| Rolling 120 months | 0.3007 | 0.1351 | 0.5217 | 0.2401 | 0.6805 | 0.3414 |

Expanding reduces one-month headline MAE by about 2.1%, while core rises about 2.7%
and three-month core rises about 7.2%. Rolling 60/120-month core one-month MAE rises
about 14.6%/17.0%. These are mixed development results, not established gains on an
untouched holdout. They do not justify replacing the default across all items.

At the item level, expanding helps used vehicles (1.3159 → 1.2244), food away
(0.2639 → 0.2200), OER (0.0993 → 0.0865) and rent (0.1056 → 0.0944), but energy
worsens (3.2173 → 3.2898), as do airfares and the legacy insurance residual. Individual
improvements do not guarantee a better aggregate because weights and error
cancellation matter. No per-item winners were selected after looking at these
results; such a hybrid would require a separate chronological selection test and
the corrected basket's promotion gates.

For origins before December 2022, the frozen specification clips to the available
origin and therefore equals expanding. It does **not** fit through December 2022
and then backtest earlier dates. Thus the 2020–2021 comparison is informative about
rolling windows versus available-history fitting, not about a truly frozen 2022
model operating before 2022. The five-year window worsens one-month shock headline
MAE from 0.4238 to 0.4980 and core from 0.3057 to 0.3444; ten-year results are close
to expanding (0.4237 headline, 0.3050 core).

Recent nominal 90% headline bootstrap coverage is 65% for frozen and expanding,
77.5% for rolling 60 and 67.5% for rolling 120. The wider five-year intervals improve
coverage but remain below nominal. Core coverage ranges from 95% to 97.5%. These
are existing independent-item bootstrap diagnostics, not certified live calibrated
intervals or evidence that #40 has been fixed.

## Calibration and promotion boundaries

Each policy has separate rebuilt research error stores (210 retained errors per
target after the existing COVID exclusion), with policy IDs and illustrative
calibration metadata. These are isolated artifacts, not replacement production
calibrators or a prospective interval/probability evaluation.

Research forecasts are explicitly tagged. The production calibration writer rejects
research rows and tagged policies different from the live specification. The error
loader excludes research-tagged rows, and optional strict policy selection rejects
untagged or differently trained history. Walk-forward output now identifies its
expanding policy rather than leaving training behavior implicit.

The existing production error sources and old fitted bundles remain unchanged;
this task does not certify their calibration as policy-matched. In particular,
expanding walk-forward errors must not be represented as newly validated errors for
a frozen live fit. Rebuild/promote final compatible calibrators only with the basket
and cadence/vintage requirements tracked in #42/#28, and recursive uncertainty in
#40. The 16-item index basket remains unpromoted. No production calibration files
were changed by these experiments.

## Reproduction and limits

```sh
PYTHONPATH=src .venv/bin/python -m inflation.backtest.training_validation
PYTHONPATH=src .venv/bin/pytest tests/inflation/test_training_policy.py -q
```

Artifacts are in `results/backtest/inflation_training_v1/`. The report binds input,
configuration and relevant implementation hashes. This is revised-data, monthly
observation-cutoff research, not an exact daily release-vintage simulation. Fixed
basket weights/residual definitions and cached predictor histories are held common
across policies; existing basket/missing-feature limitations are not repaired by
changing the fitting window.

Validation: **908 tests passed**, with 29 existing warnings. Ten new cases cover
independent live/evaluation choices, cutoff clipping, rolling boundaries and lag
context, bootstrap error-window limits, actual bounds, model identity and data
revisions, failed refit cleanup, release-boundary live origins, research isolation
and strict policy-compatible calibration loading.
