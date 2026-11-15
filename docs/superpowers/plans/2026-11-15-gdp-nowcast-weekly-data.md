# GDP Nowcast from Weekly and Daily Data — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a bottom-up GDP nowcast. It is built from monthly, weekly and daily inputs, its seven rows sum exactly to the headline, and it has its own 80% range and signal. It sits next to the unchanged three-model forecast on the GDP card (Layout A).

**Architecture:**

- **Package.** A new package, `src/gdp/nowcast_hf/`, owns everything: the new sources (with dated, as-published storage), its config, linear row models, fitted bundle, release-causal replay, range, per-source attribution and the signal.
- **Reads, never writes.** It *reads* the forecast's monthly panel and vintage snapshots and never writes to any forecast file.
- **Runner wiring.** The runner calls it after the forecast, in a separate containment block. The GDP email card renders both.

**Tech Stack:** Python 3.12 · pandas · numpy · statsmodels/`shared.ridge_fit` · requests · `pdfplumber` or the existing PDF approach used in the scratch parser (see Task 5) · PyYAML · pytest.

**Spec:** `docs/superpowers/specs/2026-11-14-gdp-nowcast-weekly-data-design.md` (owner-approved 2026-11-15).

## Global Constraints

**Anti-goals from the spec, binding verbatim:**

- "Rows that don't add up to the nowcast, or a nowcast that silently rescales around a missing row."
- "Any look-ahead in the backtest: a value used before its publication date, or revised data standing in for what was published."
- "Changing the forecast, or forcing a refit of the forecast models."
- "Implying a row runs on weekly data when it doesn't."
- "Paid data, or sources that need a login; scraping behind a robot check."
- "Failing the daily run because a weekly source is down. A source outage leaves that input stale (shown as such) and the run continues."

**Forecast isolation:**

- **Forecast-path files are not modified** by this branch. Task 1 enforces this with a hash manifest. The files:
  - `src/gdp/config/gdp_components.yaml`, `src/gdp/config/daily_sources.yaml`
  - `src/gdp/quarterly_update.py`, `src/gdp/daily_update.py`, `src/gdp/training.py`
  - `src/gdp/models/*.py`
  - `src/gdp/data/{fred_fetcher,daily_fetcher,transforms}.py`
  - `src/gdp/nowcast/{daily_engine,hf_adjust,calibration,probability}.py`
- **New series never enter `data/processed/gdp_monthly.csv`, `gdp_quarterly.csv` or `gdp_models.pkl`.** All nowcast data lives under `data/processed/gdp_nowcast/`. Its bundle is `data/processed/gdp_nowcast_models.pkl`.
- **`signals/gdp.json` is untouched.** The nowcast publishes `signals/gdp_nowcast.json` (MacroSignal `system="gdp_nowcast"`).

**Model rules:**

- **Row models are linear in their inputs** (constant + coefficient × feature + AR term). There is no separate capped adjuster: market inputs enter as row regressors.
- **Headline = Σ weight·row** over the five growth rows, plus inventories and net exports as plain pp (weight 1.0). The weights are the forecast config's share weights, which sum to 1.03 because net exports' share is negative. They are copied into `gdp_nowcast.yaml` with that comment.
- **A missing row is `n/a`.** The headline is the sum of the available rows, with `status="partial"` and the missing rows listed. It is never rescaled.

**Release-causal availability:**

- Same-day values are excluded (the same rule as `select_vintage`: `realtime_start < cutoff`, date-only).
- Unrevised sources use a conservative publication rule, defined per source in Tasks 3–5.

**Backtest:**

- Grid: `extend_early_grid(gdp_vintages predictions grid)`. That is weekly month-1/2 dates plus the existing dates, 2016-Q1 onward.
- COVID quarters `2020-Q1..2020-Q3` are excluded from headline metrics (as in `score_comparison`).
- Horizon buckets: `1_7d, 8_21d, 22_45d, 46_75d, over75d`.

**Email:** table and inline-style HTML only (no flex, `@media` or `<style>`). Teal input ink `#0f766e`. Nowcast tile tint `#f0fdfa`, border `#99f6e4`.

**Copy, exact:**

- Tile titles: `Forecast · what BEA will print`, `Nowcast · data so far`.
- Section label: `Nowcast by component, pp · today's change`.
- Footer line 1: `Nowcast today: <source> ±x.xx · … → ±x.xx`.
- Footer line 2: `Rows sum to the nowcast x.x% · Forecast x.x% blends bridge n% · factor n% · Kalman n%`.
- Footer line 3: `Nowcast backtest MAE x.x pp · forecast x.x pp (2016–, ex-2020) at this horizon`.

**Never fail the run:** every new source fetch, the nowcast compute and its render are each contained.

**Free sources only, no new secrets.** If a step would need a `CENSUS_API_KEY`, stop and report it; don't add one.

## Review Focus

1. **Holiday-delayed weekly releases.** EIA can publish on Thursday, and DTS skips federal holidays. The as-of rules must never use a value before it was published. Tests: `test_eia_availability_is_conservative_on_holiday_week` (Task 4) and `test_dts_next_business_day_rule_skips_holiday` (Task 3).
2. **A source outage on run day** (DTS API down, EIA file 404). The input is used stale and marked stale, the run continues, and the teal line says `(stale)`. Tests: `test_compute_marks_stale_source_and_continues` (Task 10) and `test_runner_nowcast_failure_keeps_forecast_card` (Task 18).
3. **The first days of a quarter**, with no current-quarter observations. Rows fall back to constant+AR and the headline is still produced; attribution shows the new-quarter state. Tests: `test_row_forecast_on_quarter_day_one` (Task 10) and `test_new_quarter_view_has_no_today_lines` (Task 15).
4. **A row that can't be estimated** (fit failed, or all inputs missing). The headline is `partial` and still equals the sum of the shown rows; the card says which rows are excluded. Tests: `test_headline_partial_never_rescales` (Task 8) and `test_card_shows_excluded_rows` (Task 17).
5. **A shutdown month with no advance report.** It falls back to the full report as published, with no gap and no look-ahead. Test: `test_omitted_advance_month_uses_full_report_asof` (Task 5).

---

## Phase 0 — Isolation guard and scaffolding

### Task 1: Forecast-isolation guard, package and config

**Files:**
- Create: `src/gdp/nowcast_hf/__init__.py`, `src/gdp/nowcast_hf/config.py`, `src/gdp/config/gdp_nowcast.yaml`, `tests/gdp/fixtures/forecast_path_hashes.json`
- Test: `tests/gdp/test_nowcast_isolation.py`, `tests/gdp/test_nowcast_config.py`

**Interfaces — produces:**

- **`DATA_DIR = DATA_PROC/'gdp_nowcast'`, `BUNDLE_PATH = DATA_PROC/'gdp_nowcast_models.pkl'`.**
- **`load_nowcast_config(path=None) -> NowcastConfig`.** Dataclasses:
  - `NowcastConfig(rows: dict[str, RowSpec], weights: dict[str, float], contributions: tuple[str, ...])`
  - `RowSpec(key, label, inputs: list[InputSpec], ar_lag: int = 1, ridge_alpha: float = 0.0, max_abs_coef: float | None = None)`
  - `InputSpec(name, source, series, frequency: 'monthly'|'weekly'|'daily', transform, group, display)`
  
  `group` names an input group for the gate (e.g. `dts`, `eia_gasoline`, `claims`, `mortgage`, `eia_stocks`, `markets`, `capex_surveys`, `advance_trade`, `advance_inventories`, `bridge_monthly`).
- **`validate_nowcast_config(cfg)`** raises `ValueError` if:
  - the row keys are not the seven bridge keys;
  - the contribution rows aren't exactly `('inventories', 'net_exports')`;
  - any monthly `bridge_monthly` input is missing that the bridge uses for the same row. Read `gdp_components.yaml` read-only and compare by predictor name.

**The config content follows the spec's "First-pass inputs per row" table:**

- Each row keeps every bridge predictor (`group: bridge_monthly`).
- **Inventories:** replace the manufacturers' sales input with `advance_inventories`; `ridge_alpha: 5.0`, `max_abs_coef: 1.0`.
- **Net exports:** replace the full-report trade input with `advance_trade`.
- **TSA:** listed with `enabled: false` and `group: tsa_archive`.

- [ ] **Step 1: Write failing tests.**

```python
def test_forecast_path_files_unchanged():
    manifest = json.loads((FIX/'forecast_path_hashes.json').read_text())
    for rel, digest in manifest.items():
        assert sha256((ROOT/rel).read_bytes()).hexdigest() == digest, rel
def test_fred_series_set_unchanged():
    from gdp.data.fred_fetcher import _collect_fred_series, _load_config
    assert sorted(_collect_fred_series(_load_config())) == json.loads((FIX/'forecast_path_hashes.json').read_text())['__fred_series__']  # stored alongside
def test_forecast_modules_never_import_nowcast_hf():
    for rel in FORECAST_MODULES:  # quarterly_update, daily_update, training, models/*, data/fred_fetcher.py ...
        assert 'nowcast_hf' not in (ROOT/rel).read_text()
def test_config_keeps_every_bridge_predictor(): ...
def test_config_weights_match_forecast_shares_and_contribution_rows(): ...
def test_tsa_inputs_disabled(): ...
```

- [ ] **Step 2:** Generate `forecast_path_hashes.json` from the files listed in Global Constraints at branch base `08c6261`, plus the key `__fred_series__`. Commit it in this task. Run `python3 -m pytest tests/gdp/test_nowcast_isolation.py tests/gdp/test_nowcast_config.py -q`. Expected: the isolation tests PASS (files untouched) and the config tests FAIL.
- [ ] **Step 3:** Implement `config.py` and write `gdp_nowcast.yaml`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `Add GDP nowcast package, config and forecast-isolation guard`.

## Phase 1 — Data layer (own files, as-published)

### Task 2: As-published series store

**Files:**
- Create: `src/gdp/nowcast_hf/store.py`
- Test: `tests/gdp/test_nowcast_store.py`

**Interfaces — produces:**

- **Store layout.** `SeriesStore(path: Path)` stores a long CSV at `DATA_DIR/'series'/<source>.csv` with columns `series, date, value, available_from`, plus `first_seen` (when our fetch saw it).
  - `available_from` is the first ET date the value may be used, under the source's publication rule.
  - Rows are append-only. A value that later changes is stored as a new row with a later `available_from`, which is the vintage.
- **`upsert(frame) -> int`** adds only new (series, date, value) rows.
- **`asof(cutoff: date, series: str | None = None) -> pd.DataFrame`** returns the latest value per (series, date) with `available_from < cutoff`. The comparison is strict, the same as `select_vintage`.
- **`last_obs(cutoff) -> dict[str, str]`** gives the latest observation date per series.
- **`snapshot_raw(source, content: bytes, ext, run_date)`** writes `DATA_DIR/'snapshots'/<source>/<YYYY-MM-DD>.<ext>`, keeping one file per day. Writes are atomic: tmp file, then replace.

- [ ] **Step 1: Tests.**

```python
def test_asof_excludes_same_day_and_later(): ...      # available_from == cutoff → excluded
def test_revision_is_a_new_vintage_not_an_overwrite(): ...
def test_upsert_idempotent(): ...
def test_atomic_write_survives_partial_failure(tmp_path, monkeypatch): ...
```

- [ ] **Steps 2–5:** Write the tests and watch them fail, implement, watch them pass, then commit: `Add as-published series store for nowcast sources`.

### Task 3: Daily Treasury Statement source

**Files:**
- Create: `src/gdp/nowcast_hf/sources/__init__.py`, `src/gdp/nowcast_hf/sources/dts.py`, `tests/gdp/fixtures/nowcast/dts_2026-11-12.json`, `tests/gdp/fixtures/nowcast/dts_2010-03-15.json`
- Test: `tests/gdp/test_nowcast_dts.py`

**Interfaces — produces:**

- **`CATEGORIES`.** An ordered list of `(series, [regex aliases])`:
  - `dts_federal_salaries`: "Federal Salaries"
  - `dts_military_pay`: "Military Active Duty Pay"
  - `dts_defense`: `^Dept of Defense|^DoD - misc|Defense Vendor`
  - `dts_medicaid`: "Grants to States for Medicaid"
  - `dts_withheld_taxes`: "Withheld Individual/FICA" (a deposit)
  
  Aliases cover both the old and new taxonomy. Read the 2010 fixture and add the pre-2023 names it shows.
- **`fetch_dts(start: date, end: date, *, get=None) -> pd.DataFrame`** pages `accounting/dts/deposits_withdrawals_operating_cash`, using `page[size]=10000` and fields `record_date,transaction_type,transaction_catg,transaction_today_amt`. It returns long rows `series, date, value`. Unmatched categories are dropped.
- **`available_from(record_date) -> date`** is the next business day after the record date, plus one day. DTS for day D posts at about 16:00 ET on D+1, so it is usable from D+2 under the date-only rule. Use the US federal holiday calendar (`pandas.tseries.holiday.USFederalHolidayCalendar`).
- **`refresh_dts(store, run_date, *, fetch=True) -> str | None`** runs an incremental fetch from the store's last date − 10 days, saves a raw snapshot and returns an error string or None. It never raises.
- **`backfill_dts(store, start=date(2005,10,3))`** does a one-off history load in yearly pages.
- **`category_coverage(store) -> pd.DataFrame`** gives each series' non-missing share by year. The test requires ≥ 90% weekday coverage for every year ≥ 2006 for salaries, defense, Medicaid and withheld taxes. Military pay may start later; record the year it starts.

- [ ] **Step 1: Save the fixtures.** Use the live API, trimmed to the matching categories. If the 2010 query fails, retry with a smaller page size and with `filter=record_date:eq:2010-03-15`.
- [ ] **Step 2: Tests.**

```python
def test_category_aliases_match_old_and_new_taxonomy(): ...
def test_dts_next_business_day_rule_skips_holiday():
    assert available_from(date(2026,11,25)) == date(2026,11,28)   # D+1 is Thanksgiving 11-26 → posts 11-27 → usable 11-28
def test_refresh_never_raises_on_http_error(): ...
def test_backfill_coverage_report_shape(): ...
```

- [ ] **Steps 3–5:** Implement, pass the tests, then run the live backfill once into `data/processed/gdp_nowcast/series/dts.csv` and the coverage audit. Put the coverage table in the report. Commit only the code and tests: `Add Daily Treasury Statement source with category aliases`.

### Task 4: EIA weekly and TSA archive sources

**Files:**
- Create: `src/gdp/nowcast_hf/sources/eia.py`, `src/gdp/nowcast_hf/sources/tsa.py`, fixtures `tests/gdp/fixtures/nowcast/WGFUPUS2w.xls`, `WCESTUS1w.xls`, `tsa_2024.html`
- Test: `tests/gdp/test_nowcast_eia_tsa.py`

**Interfaces — produces:**

- **`EIA_SERIES`:**
  - `{'eia_gasoline_supplied': 'WGFUPUS2'}`
  - `'eia_crude_stocks': 'WCESTUS1'`
  - `'eia_total_stocks': 'WTTSTUS1'`

  Source: `https://www.eia.gov/dnav/pet/hist_xls/<ID>w.xls`, no key.
- **`fetch_eia(series_id, *, get=None) -> pd.DataFrame`** returns long rows for the full history.
- **`available_from(week_ending) -> date`** is week-ending Friday + 7 days. EIA normally releases on Wednesday (+5); +7 is a conservative rule that covers Thursday holiday releases and the date-only exclusion. Document it in the docstring.
- **`refresh_eia(store, run_date, *, fetch=True) -> str | None`** never raises.
- **`fetch_tsa_year(year, *, get=None)`** and **`refresh_tsa(store, run_date, *, fetch=True)`** archive only:
  - they parse `tsa.gov/travel/passenger-volumes[/<year>]` with a browser-like User-Agent;
  - they write `tsa.csv` and a raw snapshot;
  - `available_from = date + 2`.
  
  TSA is not used by any row (its config has `enabled: false`).

- [ ] **Tests:**
  - `test_eia_xls_parses_weekly_history`
  - `test_eia_availability_is_conservative_on_holiday_week` (Thanksgiving week 2025)
  - `test_tsa_page_parses_all_days`
  - `test_refresh_never_raises_on_http_error`
  - `test_tsa_never_reaches_row_features` (Task 7 consumes the config; this asserts `enabled: false` is honoured by `enabled_inputs(cfg)` in `config.py`)
- [ ] Implement, pass, then commit: `Add EIA weekly and archive-only TSA sources`.

### Task 5: Census advance economic indicators — true as-published history

**Files:**
- Create: `src/gdp/nowcast_hf/sources/census_advance.py`, `tests/gdp/fixtures/nowcast/advance_2017-10.pdf.txt` (extracted text of one archived report), `alfred_AITGCBS_vint.csv` (trimmed), `tab1adv.xlsx`, `tab2adv.xlsx`
- Test: `tests/gdp/test_nowcast_census_advance.py`

**Port first, because scratch is ephemeral:**

- Copy the logic of `/private/tmp/claude-501/-Users-noahc-projects-macro/edd56646-949b-4676-b58b-df4bae7e5b5b/scratchpad/advance_tsa/scripts/parse_census_pdf.py` and `fetch_alfred.py` into this module, with tests.
- If those files are gone, re-derive them from these facts (from the 2026-11-15 analysis):
  - archive page `census.gov/econ/indicators/historical_data.html`, 116 PDFs, June 2016 to Sep 2026 data;
  - each PDF gives month *m*'s advance level for the goods balance, exports and imports (SA), wholesale and retail inventories (total), and the release date;
  - ALFRED release 435 series `AITGCBS, AITGEXS, AITGIXS, AMINVTS, ARINVTS` are keyless via `alfred.stlouisfed.org/graph/alfredgraph.csv?id=X&vintage_date=d1,d2,...`.

**Interfaces — produces:**

- **`ADVANCE_SERIES`** = `advance_goods_balance`, `advance_exports`, `advance_imports`, `advance_wholesale_inventories`, `advance_retail_inventories`.
- **`build_advance_history(pdf_dir, alfred_frames) -> pd.DataFrame`** returns long rows `series, date (reference month), value, available_from` (release date + 1).
  - Through reference month 2017-11, values come **from the PDFs only**, because ALFRED's Oct–Nov 2017 trade values are wrong.
  - After that, ALFRED is primary, and a PDF value is accepted if ALFRED lacks it.
- **`refresh_advance(store, run_date, *, fetch=True) -> str | None`** downloads `census.gov/econ/indicators/tab1adv.xlsx` and `tab2adv.xlsx`, snapshots them, parses the current release and upserts it. It never raises.
- **`advance_or_full_asof(store, full_monthly_asof: pd.DataFrame, cutoff) -> pd.DataFrame`** gives the monthly `trade_balance`, `wholesale_inventories` and `retail_inventories` columns.
  - Advance values are used where they are available before `cutoff`.
  - Otherwise it falls back to the forecast snapshot's full-report value as of the cutoff. The full-report value replaces the advance value once the full report is out.

**Tests:**

```python
def test_pdf_values_used_through_2017_11(): ...
def test_alfred_used_after_2017_11(): ...
def test_omitted_advance_month_uses_full_report_asof(): ...   # 2025-09 has no advance report
def test_advance_never_available_before_release_date(): ...
def test_full_report_replaces_advance_once_published(): ...
def test_refresh_never_raises(): ...
```

- [ ] Implement, pass, run the one-off history build into `data/processed/gdp_nowcast/series/census_advance.csv`, and record row counts and a spot check of 3 months against the PDFs in the report. Commit: `Add Census advance indicators with as-published history`.

### Task 6: New FRED inputs with vintages

**Files:**
- Create: `src/gdp/nowcast_hf/sources/fred_inputs.py`
- Test: `tests/gdp/test_nowcast_fred_inputs.py`

**Interfaces — produces:**

- **`NEW_FRED = {'philly_capex': 'CEFDFSA066MSFRBPHI', 'empire_capex': 'CEFDISA066MSFRBNY', 'mortgage_30y': 'MORTGAGE30US'}`**.
- **`VintageSource(cache_dir=ROOT/'results/backtest/gdp_nowcast/input_cache')`** reuses `shared.vintage.PaginatedALFRED` and `gdp.data.vintage_inputs.select_vintage` for `NEW_FRED`.
  - Its manifest rules match `GDPVintageInputs`: complete pagination, preserved missing values, sha256.
  - `snapshot(cutoff) -> pd.DataFrame` returns a monthly or weekly frame.
- **`refresh_fred_inputs(store, run_date, *, fetch=True)`** writes the latest values into the store for live use. `available_from` is `realtime_start + 1`.
- Market inputs (dollar, oil, NFCI, spreads, yield curve) are **not refetched here**. Live use reads the forecast's `gdp_daily_hf.parquet` read-only. The backtest reads `GDPVintageInputs.snapshot(...)` daily columns.

- [ ] **Tests:** `test_vintage_snapshot_uses_realtime_start`, `test_capex_surveys_monthly_alignment`, `test_refresh_never_raises`. Implement, pass, then commit: `Add capex-survey and mortgage-rate inputs with ALFRED vintages`.

## Phase 2 — Features, row models, headline, bundle

### Task 7: Row feature builder

**Files:**
- Create: `src/gdp/nowcast_hf/features.py`
- Test: `tests/gdp/test_nowcast_features.py`

**Interfaces — produces:**

- **`qtd_yoy(daily_or_weekly: pd.Series, quarter: pd.Period, asof: date) -> float`** is the mean over observations dated from the quarter start through the last available date before `asof`. It is divided by the mean over the **same calendar span one year earlier**, minus 1, × 100. A leap day is dropped from both spans. It returns NaN when there are fewer than 2 current observations.
- **`build_panel(cfg: NowcastConfig, monthly_asof: pd.DataFrame, quarterly_asof: pd.DataFrame, store_asof: pd.DataFrame, hf_asof: pd.DataFrame, asof: date) -> pd.DataFrame`** returns a quarterly panel with every enabled input's feature column plus targets.
  - **Monthly inputs** use `gdp.data.transforms.build_bridge_quarterly` on `monthly_asof`, with advance columns overlaid by `advance_or_full_asof`. That function averages the available months; this is the v1 fill rule for unreported months, documented in the module docstring.
  - **Weekly and daily inputs** use `qtd_yoy` for the current quarter and full-quarter y/y for past quarters.
  - Monthly survey levels (capex) use the quarter mean.
  - `DTS` and the EIA volumes use `qtd_yoy`. Rates (mortgage, NFCI, spread, curve) use the QTD mean level change vs the previous quarter's mean.
- **`feature_sources(cfg) -> dict[str, str]`** maps a feature column to the input's `group`, for attribution.

- [ ] **Tests:**
  - `test_qtd_yoy_uses_same_calendar_span`
  - `test_qtd_yoy_leap_day`
  - `test_panel_never_uses_values_at_or_after_asof` (every value in the panel has `available_from < asof`)
  - `test_panel_contains_every_bridge_predictor`
  - `test_disabled_inputs_absent`
- [ ] Implement, pass, then commit: `Build release-causal quarterly panel for nowcast rows`.

### Task 8: Linear row models and headline

**Files:**
- Create: `src/gdp/nowcast_hf/rows.py`, `src/gdp/nowcast_hf/headline.py`
- Test: `tests/gdp/test_nowcast_rows.py`, `tests/gdp/test_nowcast_headline.py`

**Interfaces — produces:**

- **`RowFit(key, coefs: dict[str, float], feature_cols: list[str], resid: pd.Series, n_obs: int, kind: 'main'|'ar_only')`**.
- **`fit_row(panel, spec: RowSpec, train_end: pd.Timestamp, exclude_quarters) -> RowFit`.**
  - It uses OLS when `ridge_alpha == 0`; otherwise ridge on standardized features, with the coefficients mapped back to raw units.
  - It clips `|coef|` to `max_abs_coef` when that is set.
  - It needs ≥ 16 non-missing quarters, otherwise it falls back to `ar_only`.
  - COVID quarters are excluded from fitting rows, as the forecast's `exclude_quarters` does.
- **`predict_row(fit, panel, quarter) -> tuple[float, dict]`** returns the value and the features used. It is NaN if any required feature is missing **after one carry of the previous quarter's value**, following the bridge's `max_carry_quarters=1` rule.
- **`headline(rows: dict[str, float], cfg) -> HeadlineResult(value, status: 'complete'|'partial'|'unavailable', missing: list[str], contributions: dict[str, float])`.**
  - `contributions[k]` is `weight·row` for a growth row, or `row` for a contribution row.
  - `value == sum(contributions.values())` exactly.
  - The status is `unavailable` if all growth rows are missing.

- [ ] **Tests:**

```python
def test_row_is_linear_value_equals_const_plus_coef_dot_features(): ...
def test_ridge_shrinks_and_cap_clips_inventories(): ...
def test_insufficient_history_falls_back_to_ar_only(): ...
def test_headline_partial_never_rescales():
    r = headline({'pce_goods': 2.0, 'pce_services': np.nan, ...}, cfg)
    assert r.status == 'partial' and 'pce_services' in r.missing
    assert r.value == pytest.approx(sum(r.contributions.values()))
def test_contribution_rows_weight_one(): ...
```

- [ ] Implement, pass, then commit: `Add linear nowcast row models and exact-sum headline`.

### Task 9: Fitted bundle and refit gate

**Files:**
- Create: `src/gdp/nowcast_hf/fit.py`
- Test: `tests/gdp/test_nowcast_fit.py`

**Interfaces — produces:**

- **`NowcastBundle(fits: dict[str, RowFit], config_sha256, data_signature: dict, fitted_at, train_end, gate: dict, range_table: dict | None)`**.
- **`fit_bundle(asof: date, *, monthly, quarterly, store, hf, cfg, gate) -> NowcastBundle`.**
  - The training end is the last quarter whose advance GDP component values are known before `asof`.
  - Targets are each component's first-release values, the same as the forecast.
- **`ensure_bundle(asof, *, force=False) -> NowcastBundle`** refits only when the config sha256, the gate file sha256 or `train_end` changed. It writes `BUNDLE_PATH` atomically and never touches `gdp_models.pkl`.
- **`load_bundle() -> NowcastBundle | None`**.

- [ ] **Tests:**
  - `test_refit_only_when_config_or_train_end_changes`
  - `test_bundle_written_to_own_path_only` (with `gdp_models.pkl` present, its mtime and sha are unchanged)
  - `test_targets_are_first_release`
- [ ] Implement, pass, then commit: `Fit and gate the nowcast bundle separately from the forecast`.

### Task 10: Live compute

**Files:**
- Create: `src/gdp/nowcast_hf/compute.py`
- Test: `tests/gdp/test_nowcast_compute.py`

**Interfaces — produces:**

- **`NowcastOutput(date, target_quarter, rows: dict[str, RowOut], headline: HeadlineResult, ci: tuple[float, float] | None, stale_sources: dict[str, str], bundle_meta)`**.
- **`RowOut(value, features, coefs, inputs_used: list[str], last_obs: dict[str, str])`**.
- **`refresh_sources(run_date, *, fetch) -> dict[str, str | None]`** runs every `refresh_*` from Tasks 3–6, each in its own try, and returns a per-source error.
- **`compute_nowcast(run_date, *, fetch=True) -> NowcastOutput`.**
  - Inputs are read-only: `gdp_monthly.csv`, `gdp_quarterly.csv` and `gdp_daily_hf.parquet` via the same loaders `daily_update.py` uses. Import them; don't copy them.
  - It also reads the nowcast store, `load_bundle()`, `build_panel` and `predict_row` for the current quarter, and `headline`.
  - `ci` comes from the bundle's `range_table` (Task 14), centred on the headline value; it is None before Task 14.
  - A source is **stale** when its refresh failed or its last observation is older than its expected cadence (DTS 5 business days, EIA 10 days, advance 40 days).

- [ ] **Tests:**
  - `test_compute_marks_stale_source_and_continues`
  - `test_row_forecast_on_quarter_day_one`
  - `test_compute_reads_forecast_files_read_only` (forecast file mtimes are unchanged)
  - `test_no_bundle_raises_clear_error` (the runner catches it)
- [ ] Implement, pass, then commit: `Compute the live nowcast from stored sources and the fitted bundle`.

## Phase 3 — Full-quarter replay, gate, results

### Task 11: Nowcast release-causal replay

**Files:**
- Create: `src/gdp/backtest/nowcast_hf_replay.py`
- Test: `tests/gdp/test_nowcast_hf_replay.py`

**Interfaces — produces:**

- **`replay_grid() -> pd.DataFrame`** is `gdp.backtest.hf_training_panel.extend_early_grid(pd.read_csv(ROOT/'results/backtest/gdp_vintages/predictions.csv'))`, with `days_to_release` from `gdp.data.advance_gdp.load_advance_release_dates`.
- **`run_nowcast_replay(output=ROOT/'results/backtest/gdp_nowcast', *, disable_groups: frozenset = frozenset(), max_quarters=None) -> pd.DataFrame`** writes `predictions[__<groups>].csv` with columns `quarter, ref_date, days_to_release, actual_advance, nowcast, status, <row>_value…`.
  - Each date uses forecast monthly and quarterly snapshots from `GDPVintageInputs.snapshot(ref, 'asof')`, `SeriesStore.asof(ref)`, the `VintageSource` snapshot, and the HF daily columns from `GDPVintageInputs` daily as of `ref`.
  - **Rows refit once per quarter, at the quarter's first grid date**, using only data available then.
  - Results are cached per `(quarter, groups)` under `output/cache/` so a run can resume.
- Actuals are first-release component values and the advance headline, the same source `first_component_outcomes` uses.

- [ ] **Tests:**
  - `test_replay_uses_only_asof_data` (an injected future value never appears)
  - `test_replay_resumes_from_cache`
  - `test_disable_group_removes_its_features`
  - `test_grid_includes_month_1_and_2_dates`
- [ ] Implement, pass, then run the full replay plus one run per gateable group disabled, so that each weekly/daily group has its own counterfactual. Put the wall time in the report. Commit the code only: `Release-causal full-quarter replay for the nowcast`.

### Task 12: Forecast full-quarter replay (reach-back)

**Files:**
- Create: `src/gdp/backtest/forecast_reach_back.py`
- Test: `tests/gdp/test_forecast_reach_back.py`

**Interfaces — produces:**

- **`run_forecast_reach_back(output=ROOT/'results/backtest/gdp_forecast_reach_back', *, max_quarters=None, chunk_quarters=4) -> pd.DataFrame`** calls `gdp.backtest.nowcast_trajectory.run_trajectory` with the same arguments `vintage_replay.run(coefficient_cadence='production_gate')` builds. The only difference is `reference_grid=replay_grid()[['quarter','ref_date']]`.
  - It is resumable: each chunk is cached as `chunks/<first>_<last>.csv` with an input-hash manifest.
  - **`vintage_replay.py` is not modified.** Factor out nothing; import its helpers.
- The output has the same columns as `gdp_vintages/predictions.csv`. The rows for dates already on the old grid must equal the old predictions (`np.allclose`, tolerance `1e-9`); this proves nothing changed.

- [ ] **Step 1: Timing pilot.** Run `run_forecast_reach_back(max_quarters=2)` and record the wall time per date and per refit in the report. Extrapolate to the full grid of about 706 dates and 42 quarters.
- [ ] **Step 2: Test.** `test_reach_back_matches_existing_predictions_on_shared_dates` (the 2-quarter pilot against the matching rows of `gdp_vintages/predictions.csv`), and `test_chunk_cache_resume`.
- [ ] **Step 3:** Implement, pass, then run the full job: `python3 -m gdp.backtest.forecast_reach_back` (it resumes from cache).
- [ ] **Step 4:** Commit the code only: `Forecast full-quarter replay for reach-back evaluation`.

### Task 13: Pre-registered input gate and results doc

**Files:**
- Create: `src/gdp/backtest/nowcast_hf_report.py`, `src/gdp/config/gdp_nowcast_gate.json` (generated, then committed), `docs/GDP_NOWCAST.md`
- Test: `tests/gdp/test_nowcast_hf_report.py`

**Pre-registered gate rule.** It is fixed here and must not be tuned after seeing results.

- **Scope.** The gate applies to each weekly/daily input group: `dts`, `eia_gasoline`, `claims`, `mortgage`, `eia_stocks`, `markets`. Bridge monthly inputs, capex surveys and advance indicators are kept by owner decision.
- **Data.** For each group, compare the row the group feeds, "with" vs "without" (the Task 11 replays).
  - Paired dates 2016-Q1+, COVID quarters excluded.
  - Row error is against the first-release component value.
  - Quarter-balanced MAE: first average within each quarter, then across quarters.
- **Keep the group if both hold:**
  - **(a)** the overall quarter-balanced MAE improves by ≥ 2%, **or** the MAE in `46_75d ∪ over75d` improves by ≥ 5%;
  - **(b)** no horizon bucket gets worse by > 5%, **and** the group's main coefficient has the same sign in ≥ 70% of the quarterly refits.
- **Otherwise drop the group.** A dropped group is set `enabled: false` in the gate file and gets no teal line.

**Interfaces — produces:**

- **`evaluate_gate(replays: dict[frozenset, pd.DataFrame]) -> dict`**, written to `gdp_nowcast_gate.json` as `{group: {'keep': bool, 'metrics': ..., 'rule_version': 1}}`.
- **`write_results_doc(...)`** writes `docs/GDP_NOWCAST.md`:
  - per-row tables (with vs without, vs the bridge component from `gdp_vintages`, by horizon);
  - headline nowcast vs forecast by horizon on paired dates;
  - **forecast reach-back**: error by horizon over the whole quarter, plus "error after month 1 / 2 / 3 data";
  - **the nowcast's criteria**:
    - MAE falls with horizon (Spearman of bucket MAE vs bucket order);
    - direction on news: the share of dates where the nowcast's change and the subsequent change toward the advance value agree in sign;
    - 80% coverage by bucket (from Task 14).
- `config.enabled_inputs(cfg, gate)` honours the gate.

- [ ] **Tests:**
  - `test_gate_rule_thresholds` (synthetic replays at exactly 2% / 5% / 70%)
  - `test_gate_never_drops_owner_kept_groups`
  - `test_doc_sections_present`
- [ ] Implement, pass, generate the gate file and doc from the real replays, refit the bundle (Task 9 detects the gate sha change), then commit code, gate file and doc: `Pre-registered nowcast input gate and results`.

### Task 14: Nowcast range by horizon

**Files:**
- Create: `src/gdp/nowcast_hf/range.py`
- Modify: `src/gdp/nowcast_hf/fit.py` (store `range_table` in the bundle)
- Test: `tests/gdp/test_nowcast_range.py`

**Interfaces — produces:**

- **`fit_range_table(replay: pd.DataFrame, level=0.80) -> dict`** holds, per horizon bucket, the 80th percentile of `|nowcast − actual_advance|`, ex-COVID, from the final gated replay.
  - It is made monotone non-increasing toward the release (an isotonic pass).
  - A bucket with fewer than 12 dates borrows the next wider bucket.
- **`ci_for(range_table, days_to_release, center) -> tuple[float, float]`**.
- **`coverage_by_bucket(replay, table) -> dict`** feeds the doc.

- [ ] **Tests:** `test_range_monotone_toward_release`, `test_sparse_bucket_borrows`, `test_ci_centered`. Implement, pass, regenerate the doc coverage table, then commit: `Nowcast 80% range from replay errors by horizon`.

## Phase 4 — Attribution, signal, email, wiring

### Task 15: Per-source attribution for nowcast rows

**Files:**
- Create: `src/gdp/nowcast_hf/attribution.py` (it reuses `gdp.nowcast.attribution` helpers by import)
- Test: `tests/gdp/test_nowcast_attribution.py`

**Interfaces — produces:**

- **`build_state(output: NowcastOutput, cfg) -> dict`**, with schema 1: date, target_quarter, rows `{key: {value, coefs, features}}`, `last_obs` per input, and headline.
- **`attribute(today_state, yesterday_state, cfg) -> dict`**. Per row, `Σ coef·Δfeature` is grouped by input `group` → display source (e.g. `dts` → "Daily Treasury Statement").
  - **Credit rule.** A group is credited only if one of its inputs' `last_obs` advanced. The rest goes to `revisions`.
  - **Model updates.** A change in coefficients or model kind goes entirely to `model update`.
  - Rows sum exactly to their change, and row changes sum to the headline change. Inventories and net exports count at weight 1.
- **`build_view(output, attribution, cfg, gate, backtest_line) -> dict`** has the same top-level shape as `gdp.nowcast.attribution.build_components_view`, plus:
  - per row, `monthly_line` and `weekly_lines` (only inputs actually used and gate-kept; stale ones get the suffix ` (stale)`);
  - `headline_status`, `missing_rows`;
  - footer strings (see Global Constraints copy).
  
  States: `no_yesterday`, `new_quarter`, `ok`.
- **`save_state` / `load_previous_state`** follow the forecast attribution's pattern, at `DATA_PROC/'gdp_nowcast_attribution_state.json'`.

- [ ] **Tests:**
  - `test_rows_sum_to_headline_change`
  - `test_weekly_source_credited_only_when_last_obs_advanced`
  - `test_refit_shows_model_update`
  - `test_new_quarter_view_has_no_today_lines`
  - `test_teal_lines_only_for_used_and_kept_inputs`
  - `test_stale_suffix`
- [ ] Implement, pass, then commit: `Attribute nowcast row changes by named source`.

### Task 16: Signal and history

**Files:**
- Create: `src/gdp/nowcast_hf/publish.py`
- Test: `tests/gdp/test_nowcast_publish.py`

**Interfaces — produces:**

- **`to_signal(output) -> MacroSignal`**: system `gdp_nowcast`, `target_period` like `2026-Q4`, `point_estimate`, `ci_lower`/`ci_upper` (80%), and `components` = rows plus `headline_status` / `missing`.
- **`publish(output, *, signals_dir=SIGNALS_DIR, history=DATA_PROC/'gdp_nowcast_history.csv')`** saves the signal and appends or replaces the history row for that date. Writes are atomic.

- [ ] **Tests:** `test_signal_shape`, `test_history_same_day_rerun_replaces`, `test_gdp_json_untouched` (an existing `gdp.json` keeps the same bytes). Implement, pass, then commit: `Publish gdp_nowcast signal and history`.

### Task 17: GDP card, Layout A

**Files:**
- Modify: `src/runner/email_render.py` (`_gdp_card`), `src/runner/email_gdp_components.py` (accept the nowcast view: label, teal lines, footer lines)
- Create: `tests/shared/fixtures/gdp_card_layout_a.html`
- Test: `tests/shared/test_email_gdp_nowcast.py`

**Behaviour:**

- **When `res['nowcast_view']` is present** (Task 18 puts it on the GDP result), the card shows:
  - two tiles, using the Global Constraints copy:
    - Forecast: value, ▲/▼ today, `80% range` from the forecast's interval, P(<0);
    - Nowcast: value, ▲/▼ today, its 80% range, tint `#f0fdfa`;
  - then the existing bridge/factor/Kalman row;
  - then the components block rendered from `nowcast_view`;
  - then the probability bars.
- A `partial` headline shows `excludes <Row label>[, …] (n/a)` under the nowcast tile.
- **When `nowcast_view` is absent, malformed or failed,** the card falls back to today's card exactly: the forecast tile and the bridge `components_view` block. A test checks byte equality with the current golden for the same input.
- The Forecast tile's label switches to `80% range` only when the forecast interval is an 80% band. Otherwise it keeps its current `90% CI` text. Do not relabel a 90% interval.

- [ ] **Tests:**
  - `test_layout_a_golden`
  - `test_card_shows_excluded_rows`
  - `test_fallback_identical_to_current_card`
  - `test_email_safe_markup`
  - `test_teal_ink_only_on_weekly_lines`
- [ ] Implement, pass, then write a preview HTML to the SDD workspace for the owner. Commit: `GDP card Layout A: forecast and nowcast tiles, nowcast rows`.

### Task 18: Runner, refit hook, workflow, docs

**Files:**
- Modify: `src/runner/daily.py` (new `_run_gdp_nowcast` after `_run_gdp`), `src/runner/refit.py` (a separate `gdp_nowcast` step that calls `ensure_bundle`, contained), `.github/workflows/daily.yml` (both force-add blocks), `CLAUDE.md`, `docs/NOWCASTER_TODO.md` (#51 → closed by design; new item for TSA revisit about 2027Q1), `docs/GDP_NOWCAST.md` (operations section)
- Test: `tests/runner/test_gdp_nowcast_runner.py`

**Behaviour:**

- **`_run_gdp_nowcast(fetch, run_date, today, results, errors)`:**
  - calls `compute_nowcast`, `attribute`, `build_view` and `publish`;
  - puts `nowcast_view` and a `nowcast` headline dict on `results['gdp']` when GDP exists; otherwise it stores them under `results['gdp_nowcast']`;
  - saves the state and history only when `fetch` is true and the run date is today.
- **Error handling.** Any exception adds a `warnings` line, `GDP nowcast unavailable today`, to `results['gdp']` (or `errors['gdp_nowcast']`) and never touches the forecast result.
- **Refit.** `refit.py` runs the nowcast bundle step after the GDP refit, in its own try. On a cold start it runs the one-off source backfills (Tasks 3 and 5) once.
- **Persistence in `daily.yml`:**
  - force-add `data/processed/gdp_nowcast/series/`, `data/processed/gdp_nowcast_attribution_state.json` and `data/processed/gdp_nowcast_history.csv`, each with an `if [ -e … ]` guard;
  - raw snapshots (`data/processed/gdp_nowcast/snapshots/`) travel with the cache only;
  - `signals/gdp_nowcast.json` is covered by the existing `git add signals/`.

- [ ] **Tests:**
  - `test_runner_nowcast_failure_keeps_forecast_card`
  - `test_no_fetch_writes_nothing`
  - `test_workflow_force_adds_nowcast_paths_in_both_blocks` (each path appears in each block)
  - `test_refit_nowcast_step_contained`
- [ ] **Step:** run the full suite `python3 -m pytest -q`, then `python3 src/runner/daily.py --no-fetch` as a smoke test. The local forecast bundle is stale, so GDP may degrade; the nowcast must still render or fall back cleanly. Restore any tracked files the smoke run touched.
- [ ] Commit: `Wire the GDP nowcast into the daily run, refit and workflow`.

---

## Self-review notes

**Spec coverage** (spec item → task):

| Spec item | Task |
|---|---|
| Two numbers / Layout A | 17 |
| Rows sum exactly, never rescale | 8, 15 |
| Linear rows | 8 |
| Each row keeps the bridge inputs | 1, 7 |
| Unreported months use our own fill | 7 |
| Release-causal | 2–7, 11 |
| Own config, data and bundle | 1, 9 |
| Range by horizon | 14 |
| First-pass inputs and the advance indicators | 3–6 |
| TSA archive | 4 |
| Forecast unchanged | 1, 12 |
| #51 closed | 18 |
| Signal and history | 16 |
| Comparator `gdp_vintages` | 13 |
| Footer lines | 15, 17 |
| Fallback | 17, 18 |
| Reuse of attribution | 15 |
| Full-quarter reach-back | 11, 12, 13 |
| Looser nowcast criteria | 13 |

**Decisions made here** (the spec leaves them to the builder):

- **Market inputs are linear row regressors**, not a separate capped adjuster.
- **v1 fill rule** for unreported months: the average of the available months (the existing `build_bridge_quarterly` behaviour).
- **Weekly/daily feature:** QTD y/y over the same calendar span. Rates use the QTD mean change.
- **Partial headline:** shown as `partial` with the excluded rows named.
- **Share weights** are kept from the forecast config: they sum to 1.03 because net exports' share is negative.
- **Gate:** the pre-registered thresholds in Task 13.
- **Conservative publication rules:** DTS = next business day + 1; EIA = week-end + 7; TSA = date + 2.
