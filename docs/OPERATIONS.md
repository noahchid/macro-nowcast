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
| `BLS_CONTACT_EMAIL` | Contact address BLS requires in the User-Agent for the CPI release-schedule page; sent only to bls.gov. Without it the CPI calendar refresh returns HTTP 403 and the last verified schedule is kept. Any monitored address works. |
| `PRIVATE_DATA_TOKEN` | Fine-grained token with **Contents: read and write** on the private data repo only (see below). `daily.yml`, `refit.yml` and `manheim.yml` fail without it. |
| `BLS_API_KEY` | BLS Public Data API key for the release desk's CPI reviews (owner to add). |
| `CLOUDFLARE_API_TOKEN` | Cloudflare token, Account → Cloudflare Pages → Edit, for the release desk deploy (owner to add; deploy is skipped while unset). |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account ID (set). |
| `MACRO_RESEARCH_DEPLOY_KEY` | Read-only deploy key for `noahchid/macro-research`, used by `global-brief.yml`. |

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
- `hf-refresh.yml` 22:30 UTC run also builds the release desk (`desk.build --evening`), saves records and deploys. `desk.yml` is manual only (backfill or ad-hoc rebuild).

All production writers share one concurrency group (`cancel-in-progress: false`),
preventing simultaneous pushes and model-cache mutations. A running job is never
cancelled, but GitHub keeps only one pending run per group, so a newly queued run
can replace a pending one; this is why the desk adds no scheduled workflow.

## Private data repo

This repository is public. Data owned by third parties lives in the private repo
`noahchid/macro-nowcast-data`, at the same relative paths:

- the Manheim index files and the Zillow ZORI file (`data/external/`);
- the FRED series published under third-party copyright in the backtest input caches;
- the captured Nasdaq calendar pages.

`scripts/private_data_paths.txt` is the list, and `tests/test_private_data_paths.py`
fails if any of it is tracked here. The data repo also hosts the releases that
contain raw inputs or private content: `forecast-archive-<year>`, `global-brief`,
and `manual-report-<run>` (reports from manual `daily.yml` runs).

- Workflows load it through `.github/actions/private-data`, which fails the job
  when `PRIVATE_DATA_TOKEN` cannot read the repo. `daily.yml`, `refit.yml` and
  `manheim.yml` need it; `hf-refresh.yml` and `weekly-labor.yml` do not. `ci.yml`
  loads it when the secret is available. Pull requests from forks run without it,
  and the tests that need it skip.
- `manheim.yml` pushes new Manheim files to the data repo with
  `scripts/sync_private_data.sh push`.
- Locally, `scripts/sync_private_data.sh pull` clones the data repo into
  `.private-data/` (gitignored) and copies its files into place. Run `push` after
  a backtest refreshes one of the listed caches.
- To add a new third-party file: add its path glob to the list, then run `push`
  and `git rm --cached` it here.

## Cold-start behavior

`daily.yml` detects missing monthly frames and runs a full refit. Labor's full
refit fetches roughly 18 years of weekly claims history, so the claims model can
be reconstructed without an Actions cache. `runner/health_check.py` fails the
run before nowcasting if any required bundle/model is missing or unfitted.

## Claims bands and first-print ledger

The claims point is a log-scale Huber fit (`claims_log_huber_v1`); a saved level
fit is refit automatically on the next daily run. Its 90% band and threshold
probabilities use the last 52 released log errors in the 1-day (Mon–Wed) or
7-day (Thu–Fri) bucket: the tracked replay seed `src/labor/config/claims_error_seed.csv`
plus observed errors of archived same-day (`observed_run`) forecasts of the same
version. Observed outcomes come from `data/processed/claims_first_release.csv`,
which live daily runs append the first time a week is published (never on
`--date` reruns); `daily.yml` restores and commits it. Other horizons, such as
release gaps, fall back to the bootstrap and the signal's `interval_method`
says so. A 0% probability means no error in the window reaches the threshold
(resolution about 2%). See [claims stability](CLAIMS_STABILITY.md).

## GDP early-quarter government backup and notices

The government bridge's federal-expenditure input is released with the previous
quarter's advance GDP, so for about four weeks after each quarter starts the
primary cannot forecast. It now falls back to an own-growth AR model (best of the
tested backups on all 168 early-quarter dates since 2016; see
`docs/GDP_GOVERNMENT_VALIDATION.md`). Routine release fallbacks (goods, net
exports, government) are recorded in the operational receipt but no longer appear
in the email's warning block; missing forecasts and missing models still do.

## Storage: what is kept where

| Store | Holds | Retention |
|---|---|---|
| Git (committed every run) | signals, nowcast histories, forecast/operations records, refit receipts and versions, calibration state, claims first prints, Fed history | permanent |
| Actions cache `macro-data-*` | all of `data/processed`, including the full content-addressed snapshot store | each cache writer prunes to the newest 3 entries |
| Release assets `forecast-archive-<year>` in the private data repo | every snapshot blob, bundled as `blobs-<run>.tar.gz`; `forecast_archive/release_blobs.txt` lists what is uploaded | permanent |

The daily run publishes every local blob missing from that manifest, whichever
workflow captured it, and a failed upload is retried by the next run. A failed
publish turns the job red after the report is sent and state is saved. GitHub
states no total-size or bandwidth limit for release assets, only under 2 GiB per
file and 1,000 assets per release, which is why each year has its own release. A
normal day adds about 1 MB of blobs; a GDP refit adds the ~76 MB model (about 33 MB
compressed), dominated by the Kalman model's stored filter/smoother output.

No workflow uploads Actions artifacts any more; manual-run reports go to
`manual-report-<run>` releases in the private data repo. Caches have a separate
10 GB limit. Runs that reach the nowcast save their cache even if
the job ends red. Before this, failed runs discarded that day's state (15–19 Oct
2026): 18 blobs (2.5 MB) referenced by those receipts were lost, and the audit below
lists them as missing.

### Auditing or restoring snapshots

```bash
GH_REPO=noahchid/macro-nowcast-data PYTHONPATH=src python -m runner.archive_release restore --dest /tmp/blobs --status-file /tmp/restore.json
```

This downloads every archive release, verifies each blob against its hash, and
lists any blob a receipt references that could not be recovered. It exits non-zero
when anything is missing, so the known October gap reports `incomplete`. It never
replaces a differing local file or deserializes a model.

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


## Freshness investigation (2026-09-10)

The September 9 daily and September 10 HF jobs completed their source fetches.
The labor warning counted the observation week rather than publication lag:
week-ending August 29 initial claims remained the latest release on September 9.
Claims checks now inspect each series separately and allow its publication lag,
weekly cadence, and Thursday ingestion window; missing Friday updates warn.
Continued claims and insured unemployment lag initial claims by an extra week.
This is a cadence/grace rule, not a complete holiday-release calendar.

The reproduced GDP notice was the HF model adjustment reaching its safety cap,
not stale GDP data. The combined report now labels the shared warning box
"Data and model notices"; the safety cap and its notice remain in effect.

Daily CI previously refit with `--no-refresh`, so monthly releases could wait
until the 15th. It now uses the existing full refresh/refit path: one deduplicated
FRED monthly batch plus quarterly GDP fetching; GDP retains its vintage gate.
Monthly cache fallbacks preserve raw levels and recompute transforms, including
first-differenced payrolls. Labor/GDP HF merges preserve non-null cached cells
when a provider returns partial data and accept new revisions.

All production data-cache keys use `github.run_id` plus `github.run_attempt`.
Unlike `run_number`, these do not collide across the separate workflows.
The shared restore prefix and serialized production writes are retained.

Validation: 350 offline tests passed; a full live-data refresh/refit and no-email
daily run completed successfully on September 10. CPI inputs advanced from
June to July and AHE from July to August compared with the September 9 production
log. The final report had no freshness warnings; the GDP adjustment-cap notice
remained. Artifact/signal health checks passed. These fixes are isolated from
the unpublished Fed monitor on branch `fix/data-freshness`.

Reference: [DOL September 3 claims release](https://www.dol.gov/sites/dolgov/files/OPA/newsreleases/ui-claims/20261453.pdf).


## Combined Fed monitor release

The freshness fixes and Fed monitor ship together. The daily workflow accepts
`send_email=false` for manual production validation; scheduled runs still send
email. Manual runs upload the combined report, meter PNG and Fed audit JSON as
a seven-day Actions artifact. They still refresh caches and persist genuine
forecast history. Use `gh workflow run daily.yml -f send_email=false` to validate
production without sending an extra report. Fed cold starts use the reviewed
`artifacts/fed_model.json` seed, and future refits remain cadence-gated.

## Release desk

A private static site (CPI and FOMC release reviews) built by CI and deployed to
Cloudflare Pages behind Cloudflare Access. Records in `data/desk/` contain Nasdaq
consensus, so they live only in the private data repo (`data/desk/*/*.json` is in
`scripts/private_data_paths.txt`); the rendered `results/desk_site` is never
committed and never uploaded as an Actions artifact or printed in logs.

**Build and deploy.** `daily.yml` runs the desk build inside `runner/daily.py`;
the 22:30 UTC `hf-refresh.yml` run (`python -m desk.build --evening`, gated on `github.event.schedule`) does the evening build, and dispatch-only `desk.yml` the backfill. Each then
runs "Save release desk records" (`scripts/sync_private_data.sh push` with
`PRIVATE_DATA_INCLUDE_DESK=1`, which copies every private-data glob, desk records
included, and commits whatever changed) and
"Deploy release desk" (`scripts/deploy_desk.sh`: pinned wrangler 3.114.17, three
attempts with 20s/40s sleeps, project `release-desk`, branch `main`). Both steps
are `continue-on-error`; deploy is skipped while `CLOUDFLARE_API_TOKEN` is unset (gated by a workflow-level `HAS_CF_TOKEN` flag; the token itself is only in the deploy step's env), and exits 0 with "no desk site" when `results/desk_site` is missing. In `daily.yml` both run after "Save data cache". `desk.yml` restores the Actions data cache (restore only) so backfill sees cached Nasdaq pages and the labor HF parquet.

**CI is the only writer of records.** `desk.build` and the daily runner save
records only when `GITHUB_ACTIONS=true` (or `python -m desk.build --save`), and a
local `scripts/sync_private_data.sh push` leaves `data/desk/` out unless
`PRIVATE_DATA_INCLUDE_DESK=1`, which only CI's desk save steps set. A stale local
copy pushed later would otherwise revert CI's records, and a frozen preview cannot
be rebuilt. To delete or correct a record, do it in the data repo
(`noahchid/macro-nowcast-data`, `data/desk/<kind>/<event>.json`) directly, never by
pushing from a checkout. A run for a past date (`runner/daily.py` with an earlier
run date) is a replay: no previews, no render, no save.

**One-time setup.**
- Cloudflare Pages project `release-desk` (direct upload). Its domain is
  `release-desk-cdg.pages.dev` (the plain name was taken). Done.
- Zero Trust Access self-hosted application covering `release-desk-cdg.pages.dev`
  and `*.release-desk-cdg.pages.dev`, using the reusable owner-only email
  one-time-PIN policy. Done.
- Secret `CLOUDFLARE_ACCOUNT_ID`: set. Done.
- Remaining for the owner: secret `CLOUDFLARE_API_TOKEN` (Account → Cloudflare
  Pages → Edit) and secret `BLS_API_KEY`. `BLS_CONTACT_EMAIL` is already used for
  the calendar and is reused here (BLS rejects requests without a contact in the User-Agent).

**Backfill (once).** Records past their 7-day window never update, so set
`BLS_API_KEY` first, then dispatch `desk.yml` with input `backfill=6`
(`gh workflow run desk.yml -f backfill=6`), which runs
`python -m desk.build --backfill 6`, then renders the site so the deploy step
publishes the new reviews. Without `BLS_API_KEY` both the `desk.yml` step and the
CLI refuse the backfill (BLS serves only 25 series per request without a key, and a
backfilled review is never rebuilt). The CLI also refuses `--backfill` together with
`--evening` or `--no-fetch`. BLS responses that were truncated ("reduced to the
system-allowed limit"), throttled ("threshold") or missing a requested series are
errors, so the review stays pending instead of filling with half the catalog.

**Failure modes.** A failed build leaves the previously deployed site in place.
A failed records push is retried by the next run (push is idempotent). A failed
deploy (Cloudflare "Unknown internal error") is retried in-script, then logged and
skipped; the next run redeploys. A missing token silently skips the deploy.
