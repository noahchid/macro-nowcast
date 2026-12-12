# Macro Nowcast

Unified daily macro nowcaster: labor market (regime signal + claims /
unemployment / NFP forecasts) + CPI inflation (17-item bottom-up nowcast)
+ GDP (bridge + factor + Kalman-DFM ensemble, QoQ SAAR nowcast).
Merged from `../labor`, `../fed-inflation-forecast`, and `../gdp`
(all archived, unchanged).

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # add FRED_API_KEY, EIA_API_KEY

# Refit models (full FRED refresh via ONE shared batch; --no-refresh = cached CSVs)
python src/runner/refit.py --no-refresh

# Daily nowcast (--no-fetch = cached high-frequency data)
python src/runner/daily.py --no-fetch

# Tests (~1500)
python -m pytest tests -q
```

## Architecture

- `src/shared/` — cross-system code, exactly one copy of each:
  - `calibration.py` — Phase-1 OOS calibration (split-conformal intervals,
    t-blend threshold probabilities, isotonic layers). Superset of the two
    repos' parallel implementations; divergences are explicit flags
    (`method="quantile"|"rank"`, `cap_extremes` for GDP's rank caps,
    `MIN_PROB_N`=20 vs `MIN_PROB_N_EMP`=12, `ISO_SHRINKAGE`).
  - `fred.py` — single-session FRED batch across all system configs,
    persisted as PER-SYSTEM frames `data/processed/{system}_monthly.csv`
    (never a shared macro_monthly.csv — see the GDP integration spec).
  - `paths.py`, `signal.py` (MacroSignal), `ridge_fit.py` (TimeSeriesSplit
    CV), `model_io.py`.
- `src/labor/`, `src/inflation/`, `src/gdp/` — the ported systems. Module
  layout follows the source repos; per-system data artifacts are prefixed
  (`labor_models.pkl`, `inflation_daily_hf.parquet`, `gdp_monthly.csv`,
  `gdp_models.pkl`, `gdp_quarterly[_advance].csv`, ...).
- `src/{system}/interface.py` — the runner contract: `REFIT_CADENCE`
  (`"monthly"`; GDP declares `"quarterly"`) plus `refit()` and
  `daily_nowcast()`. The heavy lifting stays in the ported
  `{system}/daily_update.py` / `{system}/monthly_update.py` (GDP:
  `quarterly_update.py`) pipelines so outputs match the standalone repos
  exactly.
- GDP particulars: BEA stays GDP-local (`gdp/data/bea_fetcher.py`, needs
  `BEA_API_KEY`); refit gates on the BEA vintage (`last_gdp_vintage` =
  max quarter + row count + last-row hash, persisted in the bundle —
  unchanged vintage short-circuits before model fitting, `force=` to
  bypass). The runner owns the gdp daily-nowcast history I/O and threads
  `seed=42` into the engine bootstrap for reproducible signals.
- `src/runner/` — `daily.py` (each system in try/except; a failure yields a
  degraded combined report with an error banner, not a dead email),
  `refit.py` (cadence-gated), `report.py` (combined text+HTML: error banner,
  data and model notices on top, summary with calibrated 90% CIs, then verbatim
  per-system sections). The GDP card includes a "Where Qn growth comes from"
  components section (`email_gdp_components.py`, view from
  `gdp/nowcast/attribution.py`); the runner persists its day-to-day state to
  `data/processed/gdp_attribution_state.json` (last 10 days, keyed by date).
- Release calendar (`src/shared/release_calendar/`): `daily.py` refreshes the
  official BLS/BEA/Census/G.17/FOMC store (`data/processed/release_calendar.json`
  + `release_calendar_receipts/`) before the Fed monitor, which reads FOMC days
  from it (`MEETINGS` is the seed). After the monitor it builds the email's "This
  week's releases" block (Nasdaq consensus, cached in `nasdaq_calendar/`; Last
  and Actual from FRED where the release list names a `fred` series, cached in
  `weekly_releases_fred.json`; neither committed) and saves pre-release nowcasts to `weekly_releases_state.json` only
  on a fetching run for today. Any failure is one warning line, never a dead run.

- GDP weekly-data nowcast (`src/gdp/nowcast_hf/`, results and operations in
  `docs/GDP_NOWCAST.md`): a second GDP number, "Nowcast · data so far", beside the
  forecast ("what BEA will print"). Seven linear rows (one per bridge component) on
  first-release targets, with weekly/daily inputs (DTS, EIA, TSA, Census advance
  indicators, new FRED series) kept only if they passed the pre-registered gate
  (`src/gdp/config/gdp_nowcast_gate.json`). Headline = sum of the rows; a missing row
  is `n/a` and the headline `partial`, never rescaled. The runner's `_run_gdp_nowcast`
  (after `_run_gdp`) puts `nowcast` + `nowcast_view` on the GDP result, and the card
  renders Layout A. Any failure adds the notice `GDP nowcast unavailable today` and the
  card falls back to the forecast card. The refit's contained `_refit_gdp_nowcast`
  step refreshes its first-release target cache and calls `fit.ensure_bundle`.
  - Files: config `src/gdp/config/gdp_nowcast{.yaml,_gate.json,_range.json,_backtest.json}`;
    store `data/processed/gdp_nowcast/series/` (committed), raw `snapshots/` (cache only,
    pruned after 400 days), new-FRED vintage cache `input_cache/` (cache only),
    `target_cache/` (committed), bundle `data/processed/gdp_nowcast_models.pkl`,
    `gdp_nowcast_history.csv` and `gdp_nowcast_attribution_state.json` (committed),
    signal `signals/gdp_nowcast.json`.
  - Isolation guard: the nowcast never changes the forecast. `tests/gdp/test_nowcast_isolation.py`
    pins the forecast-path files by hash (`tests/gdp/fixtures/forecast_path_hashes.json`),
    pins the FRED series set, and checks that no forecast module imports `nowcast_hf`.
    New series never enter `gdp_monthly.csv`, `gdp_quarterly.csv` or `gdp_models.pkl`,
    `signals/gdp.json` is untouched, and the forecast's `results/backtest/gdp_vintages/input_cache`
    is only read.

- Release desk (`src/desk/`): private static site of CPI and FOMC release reviews, built by
  `desk.build` (daily runner hook; the evening build runs in `hf-refresh.yml`, and `desk.yml` is
  dispatch-only for backfill), rendered to `results/desk_site`, deployed to Cloudflare Pages behind
  Access. Records in `data/desk/` hold Nasdaq consensus and live only in the private data repo;
  never commit them or the rendered site. Only CI saves and pushes records (`GITHUB_ACTIONS` or
  `--save`; `sync_private_data.sh push` skips `data/desk/` without `PRIVATE_DATA_INCLUDE_DESK=1`).
  Details in `docs/OPERATIONS.md`.

## Outputs

- `signals/{system}.json` — committed MacroSignal JSONs (downstream contract):
  `labor`, `labor_claims`, `labor_unemployment`, `labor_payrolls`,
  `inflation_headline`, `inflation_core`, `gdp` (supersedes the standalone
  repo's `data/processed/latest_signal.json`), `gdp_nowcast` (the weekly-data
  nowcast; not in the health check's required set).
- `results/reports/{date}_macro_nowcast.{txt,html}` — combined daily report
  (emailed by CI); per-system reports are also written alongside.
- `data/` and `results/` are gitignored (CI persists `data/processed` via
  actions/cache).

## Public repo and private data

This repo is public. Third-party data (Manheim, ZORI, the FRED series under
third-party copyright in the backtest input caches, the captured Nasdaq calendar
pages) lives in the private `noahchid/macro-nowcast-data` repo at the same
paths. `scripts/private_data_paths.txt` lists it, `scripts/sync_private_data.sh
pull|push` moves it, and `tests/test_private_data_paths.py` fails if any of it
is tracked here. Never commit raw third-party data, Nasdaq consensus figures or
the global brief. Releases holding raw inputs or private content
(`forecast-archive-<year>`, `global-brief`, `manual-report-<run>`) live in the data
repo too, reached with secret `PRIVATE_DATA_TOKEN`. Test fixtures for Nasdaq
are synthetic (`tests/shared/fixtures/calendar/synthetic_nasdaq/`).

## CI

- `daily.yml` — weekdays 14:45 UTC: load private data → cache restore → refresh monthly/quarterly releases and refit →
  artifact health gate → `runner/daily.py` → strict signal gate → ONE combined email (Gmail SMTP; secrets
  `SMTP_USERNAME`/`SMTP_PASSWORD`/`EMAIL_TO`, plus `FRED_API_KEY`/`EIA_API_KEY`)
  → publish new snapshot blobs to the data repo's `forecast-archive-<year>` release → commit `signals/` + nowcast histories
  (incl. the GDP weekly-data nowcast's series store, target cache, history and state, force-added
  with `if [ -e … ]` guards in both the restore and commit blocks) → save cache.
- Release desk CI: the `hf-refresh.yml` 22:30 UTC run builds the desk (`desk.build --evening`) → pushes records to the
  data repo (`sync_private_data.sh push`) → `scripts/deploy_desk.sh` (pinned wrangler, retries; skipped without
  `CLOUDFLARE_API_TOKEN`). `daily.yml` runs the same save and deploy steps after "Save data cache". `desk.yml` is
  manual-only (`backfill=N`, needs `BLS_API_KEY`, restores the data cache). No scheduled entrant is added to `macro-production-write`. Never uploaded as an artifact.
- `global-brief.yml` — weekdays 13:15 UTC: checks out private `noahchid/macro-research` (secret
  `MACRO_RESEARCH_DEPLOY_KEY`, read-only deploy key), runs `global_brief.py --live`, uploads
  `global_brief.json` to the data repo's `global-brief` release; `macro/cache` persists via actions/cache.
  `daily.yml` downloads it into `results/`; `runner/global_brief.py` renders the GLOBAL card
  at the bottom (below GDP). Missing/stale (>36h) shows a one-line note, never degrades the run.
- `hf-refresh.yml` — weekdays 14:15 UTC and 22:30 UTC: no-email refresh of high-frequency FRED/EIA/labor/GDP caches after release/update windows.
- `weekly-labor.yml` — Thursdays 14:30 UTC, after the claims release: fetches
  full weekly history and refreshes the claims model in the shared cache.
- `refit.yml` — 15th of each month: refreshes the unemployment adjustment state
  (`labor.backtest.unemployment_bias --refresh-production`, non-fatal, commits
  `src/labor/config/unemployment_adjust*`), then a full refit with the shared FRED batch.
- `manheim.yml` — 8th + 23rd: scrape new Manheim used-vehicle data and push it
  to the private data repo (`data/external/`).

See `docs/OPERATIONS.md` for secrets, cold-start behavior, failure semantics,
and manual recovery.

## Calibration validation gates

Each system's Phase-1 gate must pass after touching shared/calibration.py:

```bash
PYTHONPATH=src python3 src/inflation/backtest/calibration_validation.py
PYTHONPATH=src python3 src/labor/backtest/calibration_validation.py   # slow (~1 min)
PYTHONPATH=src python3 src/gdp/backtest/calibration_validation.py
```

Outputs land in `results/backtest/{system}_calibration_validation.{csv,md}`.
Walk-forward error stores: `results/backtest/walkforward_nfp.csv` (labor),
`walkforward_results.csv` (inflation), `gdp_walkforward_results.csv` (gdp),
plus `data/processed/oos_errors*.csv` and
`data/processed/gdp_oos_error_store.json`.
GDP wires OOS-calibrated intervals only; its threshold probabilities stay
on the engine bootstrap (gate decision "keep"). GDP's conformal ranks use
`eps=0.0` (the standalone float convention its validated numbers embed).

## Conventions

- Always OOS-validate lag choices (AIC can mislead via trend alignment).
- No trading / prediction-market framing in reports or signals.
- Keep `shared/calibration.py` repo-agnostic: system wiring lives in each
  system's `nowcast/calibration_store.py`.

## Fed decision monitor

`src/fed/` adds three next-meeting meters: observed-data policy model, the same
model with nowcast inputs, and an independent CME futures benchmark. Initial
walk-forward validation leaves the model in research status (weak cut recall).
`python -m fed.backtest --if-needed` maintains the fitted JSON artifact; the
daily runner reuses existing caches and refreshes dated settlements. Decision
day freezes at 2pm ET, with three-way postmortems and paired prospective scoring.
See `docs/FED_MONITOR.md` for data vintages, methodology, tests and limitations.
