# GDP input vintage histories

Item #12 replaces revised historical model inputs with dated ALFRED snapshots
in a separate research replay. Production data, fitted bundles and emails are
unchanged. This is a validation correction, not a model promotion.

## Data contract

Every monthly predictor, quarterly component target and high-frequency series
has an explicit source identity. Existing misleading aliases remain recorded
(e.g. `cap_goods_shipments` is NEWORDER orders and `mfg_inventories` is MNFCTRSMSA
sales); a historical replay must reproduce the actual inputs rather than silently
substitute a different economic series. These aliases still need migration under
item #15.

At each forecast date, select only observations with both observation date and
vintage date strictly before the cutoff. Same-day releases are excluded because
these archives do not supply reliable intraday availability. Revisions to older
observations replace the earlier values only after the revision is available.
Missing archives are never filled from current revised caches.

Monthly changes and quarterly bridge proxies are recomputed after selection,
using explicit calendars without implicit percentage-change forward-fill.
FGEXPND is a quarterly source: a released quarter is explicitly repeated across
its three reference months for the legacy monthly-feature interface. This
expansion is audited; it is not three monthly releases. Quarterly real component
levels are converted to annualized growth after vintage selection; inventory
and net-export series are already annualized percentage-point contributions.

The isolated retrieval client checks pagination and splits requests that exceed
FRED's daily-vintage limit. This avoids the old helper's silent 100,000-record
truncation. It retains explicit missing-value releases. Cache manifests record
source coverage and hashes. Archival inception dates are not asserted to be the
original economic release dates for observations predating the archive.

## Replay contract

The comparison uses item #10's frozen 370-date grid and first-release outcome
snapshot; nine same-day/post-release dates are excluded from scoring. All
requested dates remain represented, including insufficient-history or missing
forecasts. Point comparisons use common finite forecasts; interval comparisons
also require valid bands from both policies. Reports split recent, earlier,
COVID and forecast-horizon cohorts.

Bridge, factor, Kalman and HF models all receive vintage training inputs. Each
component target keeps its own availability mask. Current target-quarter GDP
cannot enter training or autoregressive inputs. Model-fit identities include the
contents of historical inputs, so a revision can trigger refitting without a new
observation date. HF features and their fitted standardization are reconstructed
from the same available snapshot. Ensemble learning uses only earlier released
outcomes of forecasts actually emitted on the grid.

The existing baseline uses revised inputs with approximate publication lags.
Its comparison with the vintage replay combines release timing, revisions,
calendar-transform handling and refit timing. It is not an isolated estimate of
revision effects, nor an exact simulation of production's refit cadence (#13).
The optional `latest_on_available_dates` policy is explicitly a research
comparator, never labeled a real-time forecast.

Item #13 subsequently evaluated actual refit gates and interval-method
reconstruction on these vintages; see [cadence results](PRODUCTION_CADENCE_REPLAY.md).
Historical email fidelity still requires the dated-state work recorded in #24.

## Results and decision

All 370 grid dates have finite headline, bridge, factor and Kalman forecasts;
361 are strictly prerelease. All seven bridge components are available on 367
dates. Government is unavailable on December 3, 10 and 17, 2025, when fiscal
data are older than the permitted one-quarter carry. This is a visible missing
component, not a complete seven-component forecast; its fallback policy remains
under #15/#16.

| Headline MAE, GDP percentage points | Prior revised/lag replay | Revised values on available dates | Actual input vintages |
| --- | ---: | ---: | ---: |
| All prerelease | 2.441 | 2.611 | 2.558 |
| Excluding COVID | 1.509 | 1.479 | 1.531 |
| Since 2023 | 1.378 | 1.433 | 1.444 |
| Since 2025 | 1.278 | 1.394 | 1.708 |

The controlled comparison shows that revision effects vary by period. Recent
full-vintage scores are worse; this does not support a model promotion. The
existing GDP model-selection blocker #21 remains active and should use these
vintage inputs in subsequent tests. Production refit cadence remains #13.

Raw residual-bootstrap 90% coverage is 89.5% overall and 94.9% outside COVID,
but recent coverage is 100% with mean width 9.7 percentage points. Wide bands
are not evidence of precise forecasts. Recomputing the existing release-causal
conditional policy on each replay gives 82.8% overall coverage for input vintages
and 92.2% since 2023. These are development diagnostics, not validation of the
emailed production interval policy. Saved reports retain width, interval score,
RMSE, bias and matched horizon counts.

All 46 source files pass cache completeness/hash checks, but this does not mean
all histories exist for every forecast date. DTWEXBGS is unavailable on the
first 100 dates (both monthly and HF aliases), and BAMLC0A0CM on the first 257.
The net-export bridge uses its existing AR fallback on those 100 dates; the
HF layer uses its remaining available inputs. No substitute dollar index or
credit spread was introduced. `unavailable_sources.csv` and
`bridge_ar_fallbacks.csv` retain each occurrence.

The full test suite passes 658 tests with 14 existing dependency warnings.
Both complete replay runs assert unchanged input and model-source hashes.
No production refit, pipeline run, email or deployment was performed.

## Reproduction

```sh
PYTHONPATH=src .venv/bin/python -m gdp.data.vintage_inputs --fetch
PYTHONPATH=src .venv/bin/python -m gdp.backtest.vintage_replay
PYTHONPATH=src .venv/bin/python -m gdp.backtest.vintage_replay --value-policy latest_on_available_dates --output results/backtest/gdp_vintages/revised_available
PYTHONPATH=src .venv/bin/python results/backtest/gdp_vintages/postprocess.py
```

Inputs and results live under `results/backtest/gdp_vintages/`. Retrieval is
explicit; the replay runs offline. Existing production sources are read without
mutation. Model, configuration, target, input-cache and output hashes accompany
the results. Tests cover future-vintage poisoning, old-observation revisions,
calendar gaps, independent component releases, HF training, explicit reference
dates and common-cohort scoring.
