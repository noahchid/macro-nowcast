# Production Operations Runbook

## Required GitHub secrets

Configure these under **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
|---|---|
| `FRED_API_KEY` | Monthly/daily/weekly macro data |
| `EIA_API_KEY` | Inflation energy data |
| `BEA_API_KEY` | Preferred GDP NIPA source (FRED fallback is validated) |
| `SMTP_USERNAME` | Gmail sender address |
| `SMTP_PASSWORD` | Gmail App Password (not the account password) |
| `EMAIL_TO` | Daily report recipient |

The daily workflow deliberately fails loudly if any email secret is absent.
GitHub does not allow an existing secret value to be read or copied from
another repository, so the inflation repository's Gmail App Password must be
entered again for this repository (or configured as an organization secret).

## Schedules

- `daily.yml`: weekdays 14:45 UTC, after the common 8:30am ET macro release window; refit from cache, nowcast, validate signals, email, persist durable state.
- `hf-refresh.yml`: weekdays 14:15 UTC and 22:30 UTC; no-email refresh of high-frequency FRED/EIA/labor/GDP caches so data is current when new releases land.
- `weekly-labor.yml`: Thursdays 14:30 UTC; refresh/retrain claims after release.
- `refit.yml`: monthly on the 15th; shared full FRED refresh and model refit.
- `manheim.yml`: 8th and 23rd; external used-vehicle refresh.

All production writers share one non-cancelling concurrency group, preventing
simultaneous pushes and model-cache mutations.

## Cold-start behavior

`daily.yml` detects missing monthly frames and runs a full refit. Labor's full
refit fetches roughly 18 years of weekly claims history, so the claims model can
be reconstructed without an Actions cache. `runner/health_check.py` fails the
run before nowcasting if any required bundle/model is missing or unfitted.

## Manual verification

```bash
PYTHONPATH=src python src/runner/refit.py --no-refresh
PYTHONPATH=src python src/runner/health_check.py
PYTHONPATH=src python src/runner/daily.py --no-fetch
PYTHONPATH=src python src/runner/health_check.py --signals --require-finite-points
pytest -q
```

## Failure semantics

- Every system is run independently, so a surviving system still produces an
  email when another fails.
- The degraded report is emailed and durable artifacts are attempted first.
- A final workflow step then fails the job so GitHub notifications turn red.
- Artifact push uses fetch/rebase plus three retries. Because email was already
  delivered, persistence failure is warned but does not replace the report with
  a misleading pipeline failure.

## State/history rules

Daily histories are keyed by date and are idempotent. A manual same-day rerun
replaces that date's row. News decomposition selects the most recent row
strictly before the current run date, never an earlier same-day run.

## GDP source provenance

BEA is attempted with a descriptive User-Agent and retries. When unavailable,
the validated FRED component fallback is used and surfaced as a report warning.

## Dependency updates

Scheduled CI installs through `constraints.txt`. Update pins deliberately,
run the full tests and the three calibration validation gates, then force a
refit because sklearn/statsmodels pickle compatibility is version-sensitive.
