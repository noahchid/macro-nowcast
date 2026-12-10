# Release Desk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A private static site ("release desk") with a frozen preview and a release-day review for every CPI release and FOMC decision, built by CI and deployed to Cloudflare Pages behind Cloudflare Access.

**Architecture:** A new `src/desk/` package builds one JSON record per event (`data/desk/{kind}/{event_id}.json`, synced only to the private data repo), then renders every record to static HTML in `results/desk_site/`. The daily runner builds records after the weekly-releases block; a small evening workflow fills same-day FOMC decisions. CI pushes records with `scripts/sync_private_data.sh push` and deploys with Wrangler.

**Tech Stack:** Python 3.12, pandas, PyYAML, `requests`-style injected `get` callables (as in `shared/release_calendar`), plain f-string HTML with `html.escape` (no new dependencies), GitHub Actions, `cloudflare/wrangler-action@v3`.

**Spec:** `docs/superpowers/specs/2026-12-09-release-desk-design.md`

## Global Constraints

- This repo is public. Desk records, rendered HTML and consensus values are never committed here, never uploaded as Actions artifacts, and never printed in logs (the build prints counts only).
- Records live under `data/desk/` (not `data/processed/`, so the Actions cache never holds them); `data/desk/*/*.json` is listed in `scripts/private_data_paths.txt`.
- No generated prose: tables and numbers only. No trading or prediction-market framing.
- A desk failure never breaks the daily run or the email: one notice line via `runner.daily._attach_calendar_warnings`.
- A preview contains only values captured before the release time; once `now >= release_at` the preview is frozen.
- "Ours" for CPI is release to release: `NowcastResult.forecast_path[next_unpublished_month]`. The inflation signals, calibration, `forecast_tracker` recap and OOS error stores do not change.
- BLS requests send the User-Agent from `inflation.data.release_calendar.user_agent('cpi')` (contact from `BLS_CONTACT_EMAIL`); never hard-code an address. API key from env `BLS_API_KEY`.
- Dates and times in America/New_York.
- Test fixtures are synthetic (no real Nasdaq consensus).

## Review Focus

1. **Run after release with no pre-release run that week** → preview shows "No pre-release run recorded", never post-release values. Test in Task 1 (`test_preview_frozen_after_release`) and Task 5 (`test_preview_missing_when_first_run_is_after_release`).
2. **BLS API down or key missing on release day** → review shows the scoreboard from FRED/Nasdaq with detail sections listed in `pending`, and later runs fill them. Test in Task 5 (`test_review_without_bls_detail_marks_pending`).
3. **NSA-only watchlist line (smartphones)** → shows NSA m/m labeled "NSA" and y/y, never blank or SA-labeled. Test in Task 3 (`test_nsa_line_metrics_labeled`).
4. **Nasdaq has no CPI y/y consensus** → y/y consensus cell shows "—", m/m comparison still works. Test in Task 5 (`test_scoreboard_without_yoy_consensus`).
5. **Concurrent writers / stale clone** → evening and morning runs never race (shared `macro-production-write` concurrency group); records pulled at job start are the base for edits. Covered by workflow review in Task 10 (no unit test).

---

### Task 1: Event records store and privacy guard

**Files:**
- Create: `src/desk/__init__.py`, `src/desk/records.py`
- Modify: `scripts/private_data_paths.txt` (append `data/desk/*/*.json` with a comment "Release desk records (contain Nasdaq consensus)")
- Test: `tests/desk/__init__.py`, `tests/desk/test_records.py`

**Interfaces:**
- Produces:
  - `DESK_DIR: Path = ROOT / 'data' / 'desk'`
  - `load_record(kind: str, event_id: str, root: Path = DESK_DIR) -> dict | None`
  - `save_record(record: dict, root: Path = DESK_DIR) -> Path` (atomic tmp+replace, `indent=2, sort_keys=True, allow_nan=False`)
  - `load_all(root: Path = DESK_DIR) -> list[dict]` (unreadable files skipped)
  - `new_record(kind: str, event_id: str, title: str, reference: str, release_at: datetime) -> dict` → `{'schema_version': 1, 'kind', 'event_id', 'title', 'reference', 'release_at': iso, 'preview': None, 'review': None}`
  - `merge_preview(record: dict, preview: dict, now: datetime) -> dict`: if `now < release_at`, sets `record['preview'] = preview | {'as_of': now.isoformat()}` and appends `{'as_of', **preview['snapshot']}` to `record['preview_history']` (one entry per ET date, latest wins); otherwise returns record unchanged.
  - `merge_review(record: dict, review: dict, now: datetime) -> dict`: if `now < release_at` unchanged; if existing review has empty `pending` it is kept; if `now > release_at + 7 days` unchanged; else replaces with `review | {'updated_at': now.isoformat()}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_preview_frozen_after_release(tmp_path):
    at = datetime(2026, 12, 10, 8, 30, tzinfo=ET)
    r = new_record('cpi', 'cpi-2026-11', 'CPI · November 2026', '2026-11', at)
    r = merge_preview(r, {'headline_mom': 0.28, 'snapshot': {'headline_mom': 0.28}}, at - timedelta(hours=1))
    r = merge_preview(r, {'headline_mom': 0.99, 'snapshot': {'headline_mom': 0.99}}, at + timedelta(minutes=1))
    assert r['preview']['headline_mom'] == 0.28
    assert len(r['preview_history']) == 1

def test_review_kept_once_complete_and_closed_after_7_days(): ...
    # review with pending=[] is not replaced; review at release_at+8d is ignored

def test_save_load_roundtrip_and_load_all_skips_bad_json(tmp_path): ...

def test_desk_records_are_private_paths():
    assert 'data/desk/*/*.json' in Path('scripts/private_data_paths.txt').read_text()
```

- [ ] **Step 2:** Run `python -m pytest tests/desk/test_records.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement `src/desk/records.py` per Interfaces; append the path glob to `scripts/private_data_paths.txt`.
- [ ] **Step 4:** Run `python -m pytest tests/desk/test_records.py tests/test_private_data_paths.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(desk): event records with preview freeze and private storage`.

---

### Task 2: BLS client, CPI catalog and relative-importance weights

Port of `/Users/noahc/projects/macro/bls_api.py` and the catalog/weights half of `/Users/noahc/projects/macro/cpi_dashboard.py` (`fetch_catalog`, `infer_parents`, `fetch_ri_weights`, `_parse_ri_html`, `_norm`, `build_catalog`). Read both before starting.

**Files:**
- Create: `src/desk/bls.py`
- Test: `tests/desk/test_bls.py`, fixtures `tests/desk/fixtures/cu_item_sample.tsv`, `tests/desk/fixtures/ri_sample.html`, `tests/desk/fixtures/bls_api_sample.json` (synthetic, 3–6 series)

**Interfaces:**
- Produces:
  - `API_URL = 'https://api.bls.gov/publicAPI/v2/timeseries/data/'`, `CHUNK = 50`
  - `fetch_series(ids: list[str], *, start_year: int, end_year: int, get=None, cache_dir: Path = DATA_PROC/'bls_cpi') -> dict[str, pd.Series]` — POST JSON `{seriesid, startyear, endyear, registrationkey}` in chunks of 50 (BLS caps 20 years per request; split year ranges if wider); monthly `pd.Series` indexed by month-start Timestamp; `M13` dropped; per-series cache file valid 6h; series absent from BLS silently dropped; raises `BLSError` on HTTP/`REQUEST_NOT_PROCESSED` status.
  - `load_catalog(*, get=None, cache_dir=...) -> list[dict]` — each `{'code','name','display_level','parent','ancestors','is_leaf','weight'}`; selectable only, codes starting `AA` or ending `R` dropped, `is_leaf = code.startswith(('SE','SS'))`; 90-day cache.
  - `load_weights(year: int, *, get=None, cache_dir=...) -> dict[str, float]` keyed by normalized name; tries `year`, falls back to `year-1`.
  - `NON_CORE_ROOTS = {'SAF','SAF1','SA0E','SACE','SEHF','SETB','SEHE'}`; `is_core(line: dict) -> bool` (code prefix not in `('SEF','SEHE','SEHF','SETB')` and ancestors disjoint from `NON_CORE_ROOTS`).

- [ ] **Step 1: Write the failing tests**

```python
def test_fetch_series_chunks_and_parses(tmp_path):
    calls = []
    def get(url, payload): calls.append(payload); return json.loads(SAMPLE)
    out = fetch_series([f'CUSR0000S{i:03d}' for i in range(120)], start_year=2021, end_year=2026, get=get, cache_dir=tmp_path)
    assert [len(c['seriesid']) for c in calls] == [50, 50, 20]
    s = out['CUSR0000SA0']; assert s.index[-1] == pd.Timestamp('2026-10-01')

def test_fetch_series_raises_on_not_processed(tmp_path): ...
def test_catalog_parents_leaves_and_weights(): ...   # from cu_item_sample.tsv + ri_sample.html
def test_is_core_excludes_food_energy_descendants(): ...  # gasoline SS47014 under SETB01 → False; SEEE04 → True
def test_user_agent_comes_from_env(monkeypatch): ...   # no '@' in UA when BLS_CONTACT_EMAIL unset
```

- [ ] **Step 2:** Run `python -m pytest tests/desk/test_bls.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `src/desk/bls.py`. The default `get` posts with `urllib.request` and the UA from `inflation.data.release_calendar.user_agent('cpi')`, timeout 30s.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(desk): BLS CPI client, catalog and weights`.

---

### Task 3: CPI line metrics and unusual moves

**Files:**
- Create: `src/desk/cpi_detail.py`
- Test: `tests/desk/test_cpi_detail.py`

**Interfaces:**
- Consumes: Task 2 `load_catalog` output shape, `is_core`.
- Produces:
  - `line_metrics(series: pd.Series, month: str, weight: float | None, sa: bool) -> dict | None` — `{'mom','yoy','m3_ann','prev_mom','contrib_bp','sa'}`; NSA lines get `mom` from the NSA index too, `m3_ann=None`, `sa=False`; None when fewer than 14 observations through `month`.
  - `build_detail(sa: dict[str, pd.Series], nsa: dict[str, pd.Series], catalog: list[dict], month: str) -> dict[str, dict]` — per code: metrics plus `name, weight, parent, ancestors, is_leaf, core`; SA preferred, NSA fallback.
  - `unusual_moves(detail, history_sa, history_nsa, month, exclude: set[str]) -> dict` → `{'core': [...], 'outside_core': [...], 'core_contributors': [...], 'core_change_contributors': [...]}`; each entry `{'code','name','mom','yoy','z','contrib_core_bp','note','parent_name','sa'}`.

Pinned rules (from the spec):
- Pool: lines with `core=True`, minus `exclude` (fixed lines and watchlist codes).
- Scoring window: the 60 months before `month`, excluding 2020-04..2020-12; skip lines with < 36 usable months.
- SA lines: z = (mom − median) / (1.4826 × MAD) over the window's m/m. NSA lines: the same on the monthly change in y/y (pp). MAD = 0 → skip.
- `core`: |z| ≥ 3.0, sorted by |z| descending, max 10.
- `outside_core`: non-core lines with |z| ≥ 4.0 and |contribution to headline| ≥ 2.0 bp, max 5.
- `core_contributors`: top 5 by |weight/core_weight × mom × 100| (bp of core); `core_change_contributors`: top 5 by |that bp − last month's bp|. Both exclude `exclude`.
- Note: for a rise, "largest rise since YYYY-MM" = the latest earlier month with m/m ≥ this month's (or "largest rise on record" if none); for a fall, the mirror ("largest decline since"). If the sign flipped after ≥ 6 consecutive months of the other sign: "first decline in N months" / "first rise in N months" (takes precedence).
- Hierarchy: if a flagged line's ancestor is also flagged in the same list, drop the ancestor and set the child's `parent_name`.

- [ ] **Step 1: Write the failing tests**

```python
def test_steady_small_core_line_flags_on_modest_move(): ...   # weight 0.05, history ±0.1, this month +0.6 → in 'core'
def test_volatile_line_needs_large_move(): ...               # history ±3%, this month +4% → not flagged
def test_lettuce_like_food_line_never_in_core_list(): ...     # SEFL01-like code under SAF1 → only eligible for outside_core
def test_outside_core_needs_contribution_floor(): ...         # z=5 but 0.5bp → excluded
def test_excluded_codes_not_listed(): ...
def test_hierarchy_keeps_child_with_parent_name(): ...
def test_note_largest_rise_since_and_first_decline(): ...     # pins both note strings exactly
def test_nsa_line_metrics_labeled(): ...                      # SEEE04 NSA only → sa False, mom computed, m3_ann None
def test_covid_window_excluded(): ...
```

- [ ] **Step 2:** Run `python -m pytest tests/desk/test_cpi_detail.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `src/desk/cpi_detail.py`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(desk): CPI line metrics and unusual-move scoring`.

---

### Task 4: Release-to-release CPI nowcast, and the email's CPI rows

**Files:**
- Create: `src/desk/cpi_nowcast.py`
- Modify: `src/shared/release_calendar/weekly.py` (`NOWCAST_FORMAT`, `_signals`), `src/shared/release_calendar/weekly_releases.yaml` (cpi → `nowcast: cpi_headline_mom`, core_cpi → `nowcast: cpi_core_mom`), `src/runner/daily.py` (`_build_weekly`)
- Test: `tests/desk/test_cpi_nowcast.py`, update `tests/shared/test_weekly_releases.py`, `tests/shared/test_email_weekly_releases.py` where they pin the CPI y/y cell

**Interfaces:**
- Consumes: `NowcastResult.forecast_path` (`{'YYYY-MM': {'headline','core','items'}}`, y/y %), `NowcastResult.next_unpublished_month`, official values `{FRED id: {ISO date: value}}` from `official_values.fetch_official`.
- Produces:
  - `mom_from_yoy(yoy: float, level_t_minus_12: float, level_t_minus_1: float) -> float` = `((1 + yoy/100) * L12 / L1 - 1) * 100`.
  - `release_nowcast(result, levels: dict[str, dict[str, float]]) -> dict | None` → `{'reference': 'YYYY-MM', 'headline_yoy', 'core_yoy', 'headline_mom', 'core_mom', 'items_yoy': {item_key: yoy}}`; headline levels from `CPIAUCSL`, core from `CPILFESL` (observation dates `YYYY-MM-01`); `*_mom` None if a level is missing; None if `next_unpublished_month` or its path entry is missing.
  - `release_signals(nowcast: dict) -> list[dict]` → `[{'system': 'cpi_headline_mom', 'target_period': ref, 'point_estimate': headline_mom}, {'system': 'cpi_core_mom', ...}]`, skipping None values.
  - `weekly._signals` also reads each result's `release_signals` list (dicts), after `signals`.
  - `NOWCAST_FORMAT['cpi_headline_mom'] = NOWCAST_FORMAT['cpi_core_mom'] = lambda v: f'{v:.2f}%'`.
  - `runner.daily._build_weekly` computes `release_nowcast(results['inflation']['result'], official_values)` when the inflation result exists, stores it as `results['inflation']['release_nowcast']` and `results['inflation']['release_signals']` before `build_week_view`. Errors there are caught and become a warning; the weekly block still builds.

- [ ] **Step 1: Write the failing tests**

```python
def test_mom_from_yoy_matches_index_arithmetic():
    # index 100 a year ago, 103 last month, y/y 3.5% → level 103.5 → m/m = 0.4854…%
    assert mom_from_yoy(3.5, 100.0, 103.0) == pytest.approx((103.5/103 - 1)*100)

def test_release_nowcast_uses_next_unpublished_month_not_target(): ...
    # forecast_path has 2026-11 and 2026-12; next_unpublished 2026-11 → reference '2026-11', headline_yoy from path['2026-11']

def test_release_nowcast_missing_level_gives_none_mom(): ...

def test_weekly_cpi_row_shows_release_to_release_mom(): ...
    # results['inflation'] has release_signals cpi_headline_mom 0.28 for 2026-11; CPI row nowcast == '0.28%'
```

- [ ] **Step 2:** Run `python -m pytest tests/desk/test_cpi_nowcast.py tests/shared/test_weekly_releases.py -q`. Expected: new tests FAIL.
- [ ] **Step 3:** Implement `cpi_nowcast.py`, the `weekly.py`/YAML changes and the `_build_weekly` hook. Update the existing weekly tests that expected `'x.xx y/y'` in CPI rows to the new m/m cell.
- [ ] **Step 4:** Run `python -m pytest tests/desk tests/shared -q`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: track CPI release to release; email CPI rows show our m/m`.

---

### Task 5: CPI kind (preview and review)

**Files:**
- Create: `src/desk/kinds/__init__.py`, `src/desk/kinds/cpi.py`, `src/desk/config/cpi_lines.yaml`, `src/desk/config/watchlist.yaml`, `src/desk/config/cpi_hf_inputs.yaml`
- Test: `tests/desk/test_kind_cpi.py`

**Config contents (pinned):**
- `cpi_lines.yaml`: ordered `{code, label}` list: SA0 All items; SA0L1E Core; SACL1E Core goods; SASLE Core services; SAH1 Shelter; SEHA Rent; SEHC OER; SAS2RS Services ex shelter (supercore proxy); SAF1 Food; SA0E Energy; SAF11 Food at home; SEFV Food away from home; SETA01 New vehicles; SETA02 Used cars and trucks; SAA Apparel; SAM2 Medical care services; SAS4 Transportation services; SETE Motor vehicle insurance; SETG01 Airline fares; SETB01 Gasoline; SEHF01 Electricity.
- `watchlist.yaml`: `- {code: SEEE04, label: Smartphones}` with a comment that the owner edits this list.
- `cpi_hf_inputs.yaml`: `{item, input, label, source, column}` rows: energy ← gasoline_retail, oil_wti, nat_gas, electricity_price (`source: daily_hf`); airfares ← jet_fuel (`daily_hf`); transport_services ← oil_wti (`daily_hf`); used_vehicles ← manheim_yoy (`source: monthly`, column in `inflation_monthly.csv`).

**Interfaces:**
- Consumes: Tasks 1–4; inflation release calendar `inflation.data.release_calendar.load_state()['sources']['cpi']['events']` (`{YYYY-MM: ISO release time}`); `nasdaq.fetch_week` / `match_rows` (consensus for entries `cpi`, `core_cpi`); `fed_decision_history.json`; `inflation.config` item weights and groups.
- Produces (all pure given inputs; fetching happens in Task 8):
  - `event_id(reference: str) -> str` → `'cpi-YYYY-MM'`; `title(reference) -> 'CPI · November 2026'`.
  - `events(cpi_events: dict[str, str], today: date, window_days: int = 7) -> list[tuple[str, datetime]]` — references whose release is within `window_days` either side of `today`.
  - `build_preview(reference, nowcast: dict, item_meta: dict, last_month: dict, consensus: dict, hf: list[dict], history: list[dict]) -> dict` with keys `scoreboard` (headline/core × m/m/y/y: `ours`, `consensus`), `drivers` (per item: `label, group, ours_mom, last_mom, contrib_change_pp`; `ours_mom` uses the item's SA BLS index via `mom_from_yoy`, None for residual items), `hf_check` (per input: `item, label, input_change_pct, item_ours_mom, item_3m_avg_mom, agrees` = sign(input change) == sign(ours − 3m avg)), `path` (first → final from `preview_history`), `snapshot` (headline/core m/m and y/y plus `items_yoy`).
  - `ITEM_BLS_CODE: dict[str, str]` — model item key → BLS code: `fred_id[8:]` for `CUSR0000…` ids, `{'CPIENGSL': 'SA0E'}` explicitly, residual items absent.
  - `item_series` inputs: `{bls_code: SA pd.Series}` for `ITEM_BLS_CODE` values plus `SA0`, `SA0L1E` (fetched by Task 8 with Task 2's `fetch_series`); `last_month` = each item's latest released m/m from those series.
  - `build_review(reference, record: dict, detail: dict | None, history: tuple[dict, dict] | None, consensus: dict, actuals: dict, fed_history: list[dict], release_at: datetime, lines_cfg, watch_cfg) -> dict` with keys `scoreboard` (actual, ours from the frozen preview, consensus, miss vs each), `fixed_lines`, `miss_by_category` (per item: (ours_yoy − actual_yoy) × weight, pp of headline), `unusual` (Task 3 output), `watchlist`, `fed` (`market_before`, `market_after`, `model_before`, `model_after`; `after` = first record with `market_as_of >= release date` / observed provenance `cpi.period == reference`), `pending` (names of sections still missing data).
  - Actuals for the scoreboard come from FRED (`CPIAUCSL`, `CPILFESL` via official values) or Nasdaq `actual`, so the scoreboard works when BLS detail is unavailable.

- [ ] **Step 1: Write the failing tests** (synthetic inputs)

```python
def test_preview_scoreboard_and_drivers(): ...
def test_hf_check_agrees_flag(): ...                       # gasoline +5% and energy ours above 3m avg → agrees True
def test_preview_missing_when_first_run_is_after_release(): ...  # via merge_preview: record['preview'] stays None; renderer text tested in Task 7
def test_scoreboard_without_yoy_consensus(): ...           # consensus {'headline_mom': 0.3} only → yoy consensus None, miss vs consensus computed for m/m
def test_review_without_bls_detail_marks_pending(): ...    # detail=None → pending ⊇ {'fixed_lines','unusual','watchlist'}; scoreboard present
def test_fed_implications_pending_until_next_morning(): ... # no record with market_as_of >= release date → 'fed' in pending
def test_miss_by_category_uses_frozen_preview_items(): ...
def test_watchlist_codes_excluded_from_unusual(): ...
```

- [ ] **Step 2:** Run `python -m pytest tests/desk/test_kind_cpi.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `src/desk/kinds/cpi.py` and the three YAML files.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(desk): CPI preview and review`.

---

### Task 6: FOMC kind

**Files:**
- Create: `src/desk/kinds/fomc.py`
- Test: `tests/desk/test_kind_fomc.py`

**Interfaces:**
- Consumes: `fed.monitor.decision_days`, `fed_decision_history.json` records (schema 2: `generated_at`, `meeting_date`, `eligible_for_review`, `views.{observed,nowcast,market}.{probabilities,call,available}`, `postmortem`), `fed.live.load_series(...)[0]['rate']` for the current range, Nasdaq row "Fed Interest Rate Decision" (`actual`).
- Produces:
  - `event_id(meeting: date) -> 'fomc-YYYY-MM-DD'`; `title -> 'FOMC · December 2026'`; `release_at` = meeting 14:00 ET.
  - `build_preview(meeting, history, current_upper: float | None) -> dict | None` — from the latest record with `meeting_date == meeting`, `eligible_for_review`, `generated_at < 14:00 ET`: per view `{label, call, probabilities}`, plus `current_range` (`f'{upper-0.25:.2f}–{upper:.2f}%'`). None if no such record.
  - `build_review(meeting, history, nasdaq_decision: str | None) -> dict` — `decision` (Nasdaq actual string, e.g. "3.75%", or from the postmortem's `actual_bps` when present), `postmortem` (the latest history record's `postmortem` whose `meeting_date` equals this meeting, else None), `pending` (`['decision']` if neither source, `['scores']` until postmortem `status == 'scored'`).

- [ ] **Step 1: Write the failing tests:** preview picks the last pre-2pm eligible record; preview None without one; review with Nasdaq decision only → pending `['scores']`; review with scored postmortem → pending `[]`.
- [ ] **Step 2:** Run `python -m pytest tests/desk/test_kind_fomc.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(desk): FOMC preview and review`.

---

### Task 7: Static site renderer

**Files:**
- Create: `src/desk/render.py`, `src/desk/static/style.css`
- Test: `tests/desk/test_render.py`

**Interfaces:**
- Consumes: records (Task 1 shape with Task 5/6 sections).
- Produces: `render_site(records: list[dict], out_dir: Path, now: datetime) -> list[Path]` writing `index.html` (this week's events Mon–Sun containing `now`, then the 10 most recent reviewed events), `{event_id}.html` per record, `archive.html` (by kind, then month, newest first), `style.css` (copied). Every value passes through `html.escape`. Numbers: m/m and y/y to 2 decimals with sign, bp to 1 decimal, probabilities as whole percents.

Pinned copy:
- Preview missing before release: "Preview builds on each run until the release."
- Preview missing after release: "No pre-release run recorded."
- Review before release: "Review after the {H:MM} ET release." (CPI) / "Review after the 2:00 ET decision." (FOMC)
- Pending section: "Pending: {comma-separated section names}."
- Backfilled event: "Added at launch; no preview."
- Consensus column header: "Consensus".

- [ ] **Step 1: Write the failing tests:** each pinned string appears in the right state; a `<script>` string in a record's name is escaped; index lists this week's events; archive groups by kind; no external URLs or `<script>` tags in output.
- [ ] **Step 2:** Run `python -m pytest tests/desk/test_render.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Plain f-strings, one shared page shell, tables only, no JavaScript.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(desk): static site renderer`.

---

### Task 8: Build orchestrator and runner hook

**Files:**
- Create: `src/desk/build.py`
- Modify: `src/runner/daily.py` (call after `_build_weekly`)
- Test: `tests/desk/test_build.py`, add a case to the runner's degraded-run tests (desk raising → email still renders with the notice)

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `build_desk(now: datetime, *, results: dict | None, release_nowcast: dict | None, fetch: bool, save: bool, mode: str = 'daily', root: Path = DESK_DIR, site_dir: Path = RESULTS/'desk_site') -> list[str]` — returns notice lines. Steps: load all records; for each kind's events in the window, build/merge preview (daily mode only) and review (when `now >= release_at`); `save_record` only when `save`; always `render_site`. Each kind runs in its own try/except, adding "Release desk: {CPI|FOMC} {preview|review} unavailable". BLS fetch (all catalog SA ids, NSA fallback for missing, years `month.year-6 .. month.year`) runs only when a CPI review is due and `fetch`. Prints only `"[desk] N events, M saved, K notices"`.
  - `mode='evening'`: FOMC reviews only (Nasdaq decision), no inflation/BLS inputs, then render.
  - CLI: `python -m desk.build --evening` and `python -m desk.build --backfill N` (Task 9); `--no-fetch`.
  - Daily mode fetches the small CPI preview set (Task 5 `item_series`) whenever a CPI preview is due, and reads `results['inflation']['release_nowcast']` (Task 4).
  - `runner.daily._build_desk(fetch, today, results)` calls `build_desk(..., save=fetch and is_today)` and passes notices to `_attach_calendar_warnings`; never raises.

- [ ] **Step 1: Write the failing tests:** end-to-end on synthetic inputs (monkeypatched fetchers) writes one CPI and one FOMC record and the site files; `save=False` writes no records; a kind raising yields exactly one notice and the other kind still builds; printed output contains no consensus value from the inputs (capsys).
- [ ] **Step 2:** Run `python -m pytest tests/desk/test_build.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `build.py` and the runner hook.
- [ ] **Step 4:** Run `python -m pytest tests -q`. Expected: PASS (full suite, ~1500 tests).
- [ ] **Step 5:** Commit `feat(desk): build orchestrator and daily runner hook`.

---

### Task 9: Launch backfill

**Files:**
- Modify: `src/desk/build.py` (`backfill(n: int, now: datetime, ...) -> list[str]`)
- Test: `tests/desk/test_backfill.py`

**Interfaces:**
- Produces: `backfill(n, now, *, fetch=True, root=DESK_DIR) -> list[str]` — builds reviews for the last `n` CPI references released before `now` and the last `n` FOMC meetings before `now`; records get `'backfilled': True` and `preview: None`; existing records are never overwritten. CPI "ours" for backfilled events = the last row for that `target_month` in `inflation_daily_nowcast_history.csv`, labeled `'ours_basis': 'month-end'`; missing → None (never reconstructed). Consensus from cached Nasdaq pages if present, else None.

- [ ] **Step 1: Write the failing tests:** backfill creates review-only records flagged `backfilled`; a second backfill leaves an existing record untouched; missing month-end history → `ours` None.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(desk): launch backfill of recent CPI and FOMC reviews`.

---

### Task 10: CI, deploy and docs

**Files:**
- Modify: `.github/workflows/daily.yml`
- Create: `.github/workflows/desk.yml`
- Modify: `docs/OPERATIONS.md` (new "Release desk" section: setup, secrets, failure modes, backfill command), `CLAUDE.md` (one Architecture bullet and one CI bullet)

**Changes:**
- `daily.yml`: add `BLS_API_KEY: ${{ secrets.BLS_API_KEY }}` to `env`. After "Commit signals and nowcast history", add:
  1. "Save release desk records": `continue-on-error: true`, `env: PRIVATE_DATA_MESSAGE: "desk: records $(date)"` → `PRIVATE_DATA_REPO=$PRIVATE_DATA_REPO scripts/sync_private_data.sh push`.
  2. "Deploy release desk": `if: env.CLOUDFLARE_API_TOKEN != ''` (export secret to env at job level), `continue-on-error: true`, `uses: cloudflare/wrangler-action@v3` with `apiToken`, `accountId`, `command: pages deploy results/desk_site --project-name=release-desk --branch=main`.
- `desk.yml`: `on: schedule: cron '45 22 * * 1-5'` + `workflow_dispatch`; `concurrency: {group: macro-production-write, cancel-in-progress: false}`; `permissions: contents: read`; `env`: `TZ: America/New_York`, `PYTHONPATH: src`, `PRIVATE_DATA_REPO`, `BLS_API_KEY`, `BLS_CONTACT_EMAIL`, `FRED_API_KEY` (backfill needs BLS and FRED); steps: checkout, `./.github/actions/private-data`, setup-python 3.12, `pip install -e . -c constraints.txt`, `python -m desk.build --evening`, the same two save/deploy steps.
- No `actions/upload-artifact` of `results/desk_site` anywhere.

- [ ] **Step 1:** Make the workflow edits; run `python -c "import yaml,sys;[yaml.safe_load(open(f)) for f in sys.argv[1:]]" .github/workflows/daily.yml .github/workflows/desk.yml`. Expected: no error.
- [ ] **Step 2:** Verify `grep -rn "desk_site" .github/workflows` shows only the deploy commands (no artifact upload).
- [ ] **Step 3:** Write the docs. OPERATIONS covers the owner's one-time setup: Cloudflare account; Pages project `release-desk` (direct upload); Zero Trust → Access application on `release-desk.pages.dev` with an email one-time-PIN policy for the owner only; secrets `CLOUDFLARE_API_TOKEN` (Account → Cloudflare Pages → Edit), `CLOUDFLARE_ACCOUNT_ID`, `BLS_API_KEY`; then `python -m desk.build --backfill 6` run once via `workflow_dispatch` of `desk.yml` with an input `backfill` (add that input).
- [ ] **Step 4:** Run `python -m pytest tests -q`. Expected: PASS.
- [ ] **Step 5:** Commit `ci: build, save and deploy the release desk`.
