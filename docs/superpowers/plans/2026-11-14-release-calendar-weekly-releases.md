# Release Calendar Coverage and "This week's releases" Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one release calendar refreshed automatically from the agencies, with quieter coverage warnings, and a "This week's releases" section in the daily email.

**Architecture:** A new package, `src/shared/release_calendar/`, owns four things: the agency parsers, a validated last-good store with receipts, a throttled Nasdaq week fetch, and a pure week-view builder. The runner refreshes it, persists a small weekly nowcast-snapshot state, and hands the view to a new email block. The CPI/PCE calendar (`inflation/data/release_calendar.py`) stays the inflation models' source of truth and keeps its paths and functions. Its only changes are a 14-day coverage threshold and a merge of BEA's next-year page. The Fed monitor's decision-day lookup reads FOMC dates from the new store, with `MEETINGS` as the seed.

**Tech Stack:** Python 3.12 · pandas · requests · `html.parser` (as in #43) · PyYAML · pytest.

**Spec:** `docs/superpowers/specs/2026-11-14-release-calendar-weekly-releases-design.md`

## Global Constraints

- **No behaviour change for the inflation models.** `refresh_active`, `load_state` and `calendar_warnings` keep their signatures. CPI/PCE events for months already in the seed are unchanged. `data/processed/inflation_release_calendar.json` and `inflation_calendar_receipts/` stay in place.
- **Never extrapolate unverified dates.** A date comes from an agency page, or from a Nasdaq listing shown with the "date unconfirmed" mark (†). ISM and UMich are the exception: their date comes from Nasdaq with no mark.
- **Coverage warning:** "last verified future date under 14 days away". It applies only to full-year sources (BLS, BEA, Census, Fed G.17, FOMC). Week-ahead sources warn only when this week's fetch fails.
- **Grouped notices:** one line per source in the "Data and model notices" block.
- **Email markup:** tables and inline styles only. No flex, `@media` or `<style>`.
- **Section placement:** directly after the notices block, before the Fed card.
- **Column labels, exact:**
  - `Day`, `Release`, `Last`, `Cons.`, `Nowcast`, `Actual`.
  - Title: `This week's releases`.
  - Empty week: `No major US releases this week`.
- **Actual styling:** neutral ink, plus ▲/▼ against consensus. No red or green.
- **Network failures never fail the daily run.** With `--no-fetch`, there are no network requests and no writes to calendar caches.
- **Persisted files:**
  - Everything lives under `data/processed/`.
  - Each new file or directory is added in **both** force-add blocks of `.github/workflows/daily.yml` (around lines 75 and 321).
  - Atomic writes (tmp + replace).
- **Off limits:** no edits to `gdp_components.yaml` or any training config.
- Fetch User-Agent `macro-nowcast-calendar/1.0`. BLS gets the `BLS_CONTACT_EMAIL` contact suffix, reusing `inflation.data.release_calendar.user_agent`.

## Feasibility findings (probed 2026-11-14, read-only)

| Source | URL | Result |
|---|---|---|
| BEA current year | `https://www.bea.gov/news/schedule` | 200. Rows such as `U.S. International Trade in Goods and Services, October 2026` and `GDP (Second Estimate) and Corporate Profits, 3rd Quarter 2026`. |
| **BEA next year** | `https://www.bea.gov/news/schedule/next-year` (linked as "2027 Schedule") | 200. `Year 2027` header. PIO for December 2026 is on **January 28**, and the page has `GDP (Advance Estimate), 4th Quarter and Year 2026`. **The PCE warning's premise in the spec is wrong: BEA has posted 2027.** Merging this page fixes it. The page also contains other `Year 2026` strings; the parser must take only rows under the `Year 2027` table header. |
| Census | `https://www.census.gov/economic-indicators/calendar-listview.html` | 200, but **2027 events only**. The 2026 remainder is at `calendar-listview-2026.html`. Rows are `name · date · time · reference month · A<yyyymmddhhmm>`; the `A…` code gives the exact timestamp. Fetch both `calendar-listview-{year}.html` for the current year and the undated page. Census lists retail sales for October 2026 on **2026-11-17 8:30**. |
| Fed G.17 | `https://www.federalreserve.gov/releases/g17/release_dates.htm` | 200. `Month YYYY  DD-Month-YYYY`, with `NA` entries and occasional double dates (`03-December-2025 and 23-December-2025`). The time is not on the page: use 9:15 ET. |
| FOMC | `https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm` | 200. `fomc-meeting__month` / `fomc-meeting__date` blocks, e.g. `December` · `8-9*`. **The 2027 block lists Oct 26-27, then a "Monetary Policy Strategy Meeting", then November 16-17, and no December.** That disagrees with `MEETINGS`'s `2027-12-08`. The parser must exclude strategy meetings, and the owner should eyeball the page (see Ruling R4). |
| BLS (PPI, Employment Situation, JOLTS) | `https://www.bls.gov/schedule/news_release/{ppi,empsit,jolts}.htm` | 403 locally without a contact. CI fetches CPI fine with `BLS_CONTACT_EMAIL`. The layout matches the CPI page (`Reference month · date · time`), so reuse the CPI row rule. The tests use fixtures. |
| DOL claims | `dol.gov` | 403 locally. Claims dates come from Nasdaq (spec rule 1: week-ahead source). |
| ISM | `ismworld.org` | reCAPTCHA wall. Nasdaq supplies the date. |
| UMich | `data.sca.isr.umich.edu/release-schedule.php` | Past reports only, no forward schedule. Nasdaq supplies the date. |
| **Nasdaq** | `https://api.nasdaq.com/api/calendar/economicevents?date=D` | 200 with a bot User-Agent. **The listing for `date=D` holds events released on D−1, in ET.** The Nov 10 CPI appears under `date=2026-11-11`, and the Thursday Nov 12 claims under `2026-11-13`. **Nasdaq has no CPI y/y rows.** It has `CPI` (m/m), `Core CPI` (m/m) and index levels (see Ruling R1). Values arrive as strings, and blanks come as `" "` or `&nbsp;`. |

## Rulings made while planning

- **R1 (spec conflict).** The spec says CPI y/y rows with consensus, but there is no y/y consensus source.
  - **Ruling:** the CPI rows are Nasdaq's `CPI` and `Core CPI`, both m/m, because consensus is the owner's main ask. Their Nowcast cell shows our y/y nowcast with a faint ` y/y` suffix, for example `3.86 y/y`.
  - **Cost if wrong:** a config change of two entries plus a formatter. Flag it to the owner.
- **R2.** `census.gov`'s undated list view is the next-year page, so fetch both. The Nasdaq date offset is pinned by fixture tests, not assumed elsewhere.
- **R3.** `fed/market.py`'s two `MEETINGS` uses are also decision-day lookups. They switch to `decision_days()` too, so pricing and the monitor agree. `fed/backtest.py` is unchanged, as the spec requires.
- **R4.** FOMC: decision meetings only. Strategy meetings are excluded. If the official page and the seed disagree on a future date, the official page wins and the receipt records the change. Report the 2027 discrepancy in the PR description.
- **R5.** FOMC Last is the target range from `fed.live.load_series(...)['rate']`, which is the upper bound: `f"{upper-0.25:.2f}–{upper:.2f}%"`.

## Review Focus

1. **Nasdaq date offset at a week boundary.** Monday's events live under Tuesday's `date=`, and Friday's under Saturday's. A week fetch must query Tue…Sat to cover Mon…Fri. Test: `test_week_fetch_queries_shifted_dates` (Task 3).
2. **Run after a release with no earlier run that week.** The Nowcast cell must be a dot, never a post-release value. Test: `test_nowcast_snapshot_never_post_release` (Task 4).
3. **Holiday week with nothing listed, or Nasdaq down on a Monday.** Show official rows with blanks, or the empty line, and never drop the section. Tests: `test_nasdaq_failure_keeps_official_rows` and `test_empty_week_line` (Tasks 4 and 5).
4. **Agency page layout change.** The source keeps its last-good events and the notice names it. A malformed page never wipes the store. Test: `test_malformed_page_retains_last_good` (Task 1).
5. **DST and year rollover.** A Census January release on the next-year page, and G.17 double dates. Tests are in Task 2.

---

### Task 1: Calendar store, receipts and grouped warnings

**Files:**
- Create: `src/shared/release_calendar/__init__.py`, `src/shared/release_calendar/store.py`
- Test: `tests/shared/test_release_calendar_store.py`

**Interfaces:**
- Produces:
  - `Event = TypedDict('Event', {'release_id': str, 'reference': str, 'at': str, 'source': str})`. `at` is an ISO timestamp with the ET offset; `source` is a source key.
  - `SOURCES: dict[str, dict]` maps a source key to `{'urls': [...], 'full_year': bool, 'parser': str}`.
    - Keys: `bls_ppi`, `bls_empsit`, `bls_jolts`, `bea`, `census`, `g17`, `fomc`.
    - All of them are `full_year=True`.
  - `CACHE = DATA_PROC/'release_calendar.json'`, `RECEIPTS = DATA_PROC/'release_calendar_receipts'`.
  - `load_store(path=CACHE) -> dict`. Schema 1 is `{'schema_version': 1, 'sources': {key: {'events': [Event], 'verified_at', 'last_attempt_at', 'last_error'?}}}`. A corrupt file loads as an empty store with `cache_warning`.
  - `refresh_store(asof=None, *, fetch=True, path=CACHE, receipts=RECEIPTS, get=None, force=False) -> tuple[dict, list[str]]`.
  - `coverage_warnings(store, asof) -> list[str]`: at most one line per source.
  - `events_between(store, start, end) -> list[Event]`.
- Consumes: `eastern`, `_write` and `user_agent` from `inflation.data.release_calendar`. The parser functions come from Task 2 by name, looked up via `SOURCES[key]['parser']`. In this task's tests, inject them with `parsers=` (the keyword parameter `parsers: dict[str, Callable[[str, str], list[Event]]] | None = None` on `refresh_store`).

- [ ] **Step 1: Write the failing tests**

```python
def test_refresh_once_per_day_and_receipt_written(tmp_path): ...
    # second call within 24h with force=False makes no request; one receipt file per attempted source
def test_malformed_page_retains_last_good(tmp_path): ...
    # parser raises ValueError → events unchanged, last_error='ValueError', receipt status 'failed'
def test_past_events_preserved_future_replaced(tmp_path): ...
    # past events kept; future events replaced by parsed; changes recorded {'before','after'}
def test_coverage_warning_under_14_days_only_for_full_year():
    # last future event 13 days out → exactly one line containing 'coverage ends' ; 15 days → none
def test_warnings_grouped_one_line_per_source():
    # failed + stale(>7d) + short coverage on one source → len(lines for that source)==1
def test_no_fetch_makes_no_requests_or_writes(tmp_path): ...
```

- [ ] **Step 2:** Run `python3 -m pytest tests/shared/test_release_calendar_store.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `store.py`.**
  - Mirror #43's merge rule: keep verified past events, apply parsed future events, and retain listed-elsewhere future events only from this source's previous state.
  - Failure reasons are sanitized as in #43 (`HTTP <code>` or the exception type name).
  - Grouped line format: `"<Source label> calendar: <issue>; <issue>."` The issues are, in this order:
    - `refresh failed (<reason>), keeping last verified dates`
    - `not verified for N days`
    - `coverage ends <date> (under 14 days)`
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "Add shared release-calendar store with receipts and grouped coverage warnings"`.

### Task 2: Agency parsers, and BEA next-year for PCE

**Files:**
- Create: `src/shared/release_calendar/parsers.py`, `tests/shared/fixtures/calendar/` (trimmed saved pages: `bea_current.html`, `bea_next_year.html`, `census_2026.html`, `census_next.html`, `g17.html`, `fomc.html`, `bls_empsit.html`)
- Modify: `src/inflation/data/release_calendar.py` (the `refresh` PCE branch, the `calendar_warnings` threshold)
- Test: `tests/shared/test_release_calendar_parsers.py`, `tests/inflation/test_release_calendar_refresh.py`

**Interfaces:**
- Produces `parse_bls(html, release_id) -> list[Event]` with `release_id` in `{'ppi', 'empsit', 'jolts'}`. It reuses the CPI row rule from `inflation.data.release_calendar.parse_schedule`.
- Produces `parse_bea(html) -> list[Event]`. Its release_ids:
  - `gdp_advance`, `gdp_second`, `gdp_third`
  - `pio` (Personal Income and Outlays)
  - `trade` (`U.S. International Trade in Goods and Services`)
- Produces `parse_census(html) -> list[Event]`. Its release_ids:
  - `retail_sales` (`Advance Monthly Sales for Retail and Food Services`)
  - `durables` (`Advance Report on Durable Goods…`)
  - `housing_starts` (`New Residential Construction…`)
  - The timestamp comes from the `A<yyyymmddhhmm>` code.
- Produces `parse_g17(html) -> list[Event]` with release_id `indpro`, at 09:15 ET. `NA` entries are skipped, and double dates yield both.
- Produces `parse_fomc(html) -> list[Event]` with release_id `fomc`. The date is the last day of the range, at 14:00 ET. Strategy meetings are excluded.
- Every parser raises `ValueError` on zero events or on a date outside its year header.

- [ ] **Step 1: Save the fixtures.** Fetch each URL from the feasibility table once and trim each to its table and headers. For BLS, build `bls_empsit.html` in the same three-cell layout as the CPI fixture in `tests/inflation/test_release_calendar_refresh.py`.
- [ ] **Step 2: Write the failing tests.**

```python
def test_bea_next_year_january_pio_uses_header_year():
    assert ('pio','2026-12','2027-01-28T08:30:00-05:00') in triples(parse_bea(fx('bea_next_year.html')))
def test_bea_next_year_ignores_non_header_year_strings(): ...
def test_census_code_gives_timestamp():
    assert ('retail_sales','2026-10','2026-11-17T08:30:00-05:00') in triples(parse_census(fx('census_2026.html')))
def test_g17_double_dates_and_na(): ...
def test_fomc_decision_days_exclude_strategy_meeting():
    days = [e['at'][:10] for e in parse_fomc(fx('fomc.html'))]
    assert '2026-12-09' in days and all('Strategy' not in e['reference'] for e in parse_fomc(fx('fomc.html')))
def test_bls_empsit_rows(): ...
@pytest.mark.parametrize('parser', [...all five...])
def test_parsers_reject_empty_or_access_denied(parser): ...
# tests/inflation/test_release_calendar_refresh.py
def test_pce_merges_bea_next_year_page(tmp_path): ...   # refresh with get() serving both BEA URLs → state pce has '2026-12' at 2027-01-28
def test_coverage_threshold_is_14_days(): ...           # last event 20 days out → no 'coverage' warning; 10 days → one
```

- [ ] **Step 3: Implement `parsers.py`.** Then change the inflation `refresh`:
  - For `pce`, also GET `https://www.bea.gov/news/schedule/next-year` and merge its parsed PIO events before `validate_events`.
  - A next-year failure alone does not fail the PCE refresh. It is recorded in the receipt as `next_year_error`.
  - `source_url` stays `URLS['pce']`.
  - In `calendar_warnings`, change `45` to `14` and the message to `coverage ends within 14 days; last scheduled release <date>.`
  - Make `calendar_warnings` return one line per source: `"<CPI|PCE> calendar: <issue>; <issue>."`, keeping the same issue wording.
  - Add a test, `test_inflation_warnings_one_line_per_source`, and update the existing assertions, which use substring matches.
- [ ] **Step 4:** Run `python3 -m pytest tests/shared/test_release_calendar_parsers.py tests/inflation -q`. Expected: PASS, with the existing inflation tests unchanged except any that assert the literal "45 days".
- [ ] **Step 5:** Commit: `git commit -m "Parse BLS/BEA/Census/G.17/FOMC schedules; merge BEA next-year PIO; 14-day coverage"`.

### Task 3: Nasdaq week fetch and the curated release list

**Files:**
- Create: `src/shared/release_calendar/nasdaq.py`, `src/shared/release_calendar/weekly_releases.yaml`, `tests/shared/fixtures/calendar/nasdaq_2026-11-{11,13,18}.json`
- Test: `tests/shared/test_nasdaq_calendar.py`

**Interfaces:**
- Produces `load_release_list(path=None) -> list[dict]`. Each entry is:
  - `id`, `label` (display, e.g. `CPI, m/m`), `nasdaq_names` (an exact list).
  - `official` (a `release_id` from Task 2, or `null`).
  - `format` (one of `pct`, `k`, `m`, `index`, `rate_range`).
  - `nowcast` (one of `inflation_headline`, `inflation_core`, `labor_payrolls`, `labor_unemployment`, `labor_claims`, `gdp`, `fed`, or `null`).
  - `date_source`: `official`, or `nasdaq` for claims, ISM and UMich.
- Ships the spec's initial list. With R1 applied, the CPI rows are `CPI`, `Core CPI` (m/m) and `PPI` (m/m).
- Produces `fetch_week(monday: date, *, fetch=True, cache_dir=DATA_PROC/'nasdaq_calendar', get=None, asof=None) -> tuple[list[dict], str | None]`.
  - It returns rows `{'name', 'et_date', 'time', 'actual', 'consensus', 'previous'}` for US events whose `et_date` falls in Mon–Fri, plus an error string or None.
  - It queries `date = monday+1 … monday+5`, and sets `et_date = query_date − 1 day`.
  - There is one cache file per query date, refetched at most once per 24h. Past query dates already cached are never refetched.
- Produces `match_rows(rows, release_list) -> dict[str, dict]`, keyed by release `id`. It matches the exact name and country `United States`. Blank strings (`" "`, `&nbsp;`) become None.
- Produces `parse_value(s) -> float | None`: `"0.4%"`→0.4, `"1,697K"`→1697, `"3.75M"`→3.75, `"-404.0B"`→-404.0.

- [ ] **Step 1: Save three live payloads** for 2026-11-11, -13 and -18 as fixtures, trimmed to their US rows.
- [ ] **Step 2: Write the failing tests.**

```python
def test_week_fetch_queries_shifted_dates(tmp_path):
    asked=[]; fetch_week(date(2026,11,9), cache_dir=tmp_path, get=recorder(asked))
    assert asked == ['2026-11-10','2026-11-11','2026-11-12','2026-11-13','2026-11-14']
def test_cpi_listed_under_next_day_maps_to_release_day():
    rows,_ = fetch_week(date(2026,11,9), fetch=False, cache_dir=FIXTURES)
    assert match_rows(rows, LIST)['cpi']['et_date'] == '2026-11-10'
def test_exact_names_only(): ...   # 'Cleveland CPI' never matches cpi; 'Core CPI Index' never matches core_cpi
def test_parse_value_units(): ...
def test_nasdaq_403_returns_error_not_raise(tmp_path): ...
```

- [ ] **Step 3:** Implement. Requests send `Accept: application/json` and the calendar User-Agent.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "Nasdaq week fetch with ET date offset; curated weekly release list"`.

### Task 4: Week view builder and nowcast snapshot state

**Files:**
- Create: `src/shared/release_calendar/weekly.py`
- Test: `tests/shared/test_weekly_releases.py`

**Interfaces:**
- Consumes: `events_between` (Task 1), `inflation.data.release_calendar.load_state` (CPI dates), `fetch_week`, `match_rows` and `load_release_list` (Task 3), plus the `results` dict.
- Produces `build_week_view(today: date, now: datetime, store: dict, inflation_state: dict, nasdaq_rows: list, nasdaq_error: str | None, release_list: list, results: dict, snapshot_state: dict | None) -> tuple[dict, dict]`. It returns `(view, new_snapshot_state)`.
  - `view = {'week_of': 'YYYY-MM-DD', 'rows': [{'day': 'Tue', 'date', 'time': '8:30', 'label', 'last', 'consensus', 'nowcast', 'actual', 'direction': 'up'|'down'|None, 'unconfirmed': bool, 'is_today': bool, 'is_past': bool}], 'notices': [str]}`.
  - Rows are sorted by timestamp, then by list order.
  - Display strings are already formatted. A missing value is `None`.
- Produces `SNAPSHOT_PATH = DATA_PROC/'weekly_releases_state.json'`, `load_snapshot(path) -> dict | None` and `save_snapshot(state, path)`. The state is `{'schema_version': 1, 'week_of', 'nowcasts': {release_id: {'value', 'captured_at'}}}`. A different `week_of` means a fresh state.
- **Rules:**
  - **Week:** Monday to Friday containing `today`.
  - **Row dates:**
    - `official` entries take dates from the store, or from the inflation state for CPI.
    - If an entry has no verified date this week but Nasdaq lists it, the row shows with `unconfirmed=True` and a notice line.
    - `nasdaq` entries take Nasdaq's date with `unconfirmed=False`.
  - **Nowcast snapshot:**
    - While `now < release at`, store today's value, which overwrites the last snapshot.
    - Once `now >= release at`, show the snapshot if one exists, else None. Never use a current value after the release.
    - A row gets a nowcast only when the signal's target period equals the release's reference period. For payrolls and unemployment that is the month. For claims it is the week-ending date (Saturday) before a Thursday release. For GDP it is the quarter, and only on `gdp_advance`.
    - The CPI cells take the R1 suffix.
  - **FOMC row:**
    - Last is per R5.
    - Cons. is `results['fed']['views']['market']`, giving `'<call> <pct>%'`.
    - Nowcast is `views['observed']`.
    - Actual stays None until the next day's market data shows a target change. Render the change as `+25bp`, `−25bp` or `hold`.
  - **Direction:** compare the numeric actual with the numeric consensus. Equal values, or a missing value, give None.

- [ ] **Step 1: Write the failing tests.** Use a fake store, fake Nasdaq rows and a fake `results` with the payload shapes from the spec.

```python
def test_rows_for_cpi_week_sorted_and_flagged(): ...
def test_nowcast_snapshot_never_post_release():
    # first run of the week is Wednesday 09:45 after Tuesday's CPI → cpi nowcast None
def test_snapshot_kept_after_release(): ...       # Mon run stores 0.3; Wed run shows 0.3 even though results now differ
def test_claims_nowcast_requires_matching_week_ending(): ...
def test_nasdaq_failure_keeps_official_rows():   # nasdaq_error set → rows present, last/cons/actual None, one notice
def test_unconfirmed_mark_and_notice(): ...
def test_fomc_row_fields(): ...
def test_new_week_resets_snapshot(): ...
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement as a pure function. The I/O is limited to `load_snapshot` and `save_snapshot`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "Build the weekly releases view with pre-release nowcast snapshots"`.

### Task 5: Email block

**Files:**
- Create: `src/runner/email_weekly_releases.py`, `tests/shared/fixtures/weekly_releases_block.html`
- Modify: `src/runner/email_render.py` (`render_dashboard`: add a `weekly_releases: dict | None = None` keyword, insert the block after the notices block, extend notices with `weekly_releases['notices']`)
- Test: `tests/shared/test_email_weekly_releases.py`, `tests/shared/test_email_render.py`

**Interfaces:**
- Consumes: the `view` from Task 4.
- Produces `render_weekly_block(view: dict) -> str`.
  - Uses the mockup's palette: today's row tinted `#f7f8ff`, past rows `#fafafa`, Nowcast ink `#4338ca`, times in `FAINT`.
  - Missing values: Nowcast renders `·`; Last, Cons. and Actual render empty; `unconfirmed` adds `†` after the label, with a footnote `† date not yet confirmed by the publisher`.
  - The day name is shown only on the first row of each day.

- [ ] **Step 1: Write the failing tests.**

```python
def test_block_is_email_safe(): assert not re.search(r'display:\s*flex|@media|<style', html)
def test_golden_snapshot(): assert render_weekly_block(VIEW) == fixture('weekly_releases_block.html')
def test_empty_week_line(): assert 'No major US releases this week' in render_weekly_block({'week_of':'2026-11-23','rows':[],'notices':[]})
def test_actual_neutral_with_arrow(): ...   # actual cell contains ▲ and no '#dc2626'/'#059669'
def test_dashboard_places_block_after_notices_before_fed(): ...
def test_dashboard_survives_malformed_view(): ...   # weekly_releases={'rows':'bad'} → dashboard renders, block absent
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Wrap the call in try/except inside `render_dashboard`, the same guard as the GDP components block.
- [ ] **Step 4:** Run `python3 -m pytest tests/shared -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "Render This week's releases in the daily email"`.

### Task 6: Fed decision days from the official calendar

**Files:**
- Modify: `src/fed/monitor.py` (add `decision_days()`; make `next_meeting` and `postmortem` use it), `src/fed/market.py` (lines ~60 and ~81, per R3)
- Test: `tests/shared/test_fed_monitor.py`

**Interfaces:**
- Produces `decision_days(store: dict | None = None) -> tuple[date, ...]`.
  - It takes the verified `fomc` events from `load_store()` when present, and unions them with the past `MEETINGS` (before today).
  - Future dates come from the store when it holds any future FOMC event; otherwise from `MEETINGS`.
  - `MEETINGS` stays, as the seed.

- [ ] **Step 1: Write the failing tests.**

```python
def test_decision_days_prefer_official_future(): ...  # store future [2027-11-17] replaces seed 2027-12-08
def test_decision_days_fall_back_to_seed_when_store_empty(): ...
def test_next_meeting_uses_decision_days(monkeypatch): ...
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Cache the loaded store once per process.
- [ ] **Step 4:** Run `python3 -m pytest tests/shared/test_fed_monitor.py tests/shared/test_fed_robustness.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "Fed monitor reads FOMC decision days from the official calendar"`.

### Task 7: Runner, workflow and docs wiring

**Files:**
- Modify: `src/runner/daily.py`, `.github/workflows/daily.yml` (both force-add blocks), `CLAUDE.md` (one runner bullet), `docs/NOWCASTER_TODO.md` (#52 progress note), `docs/INFLATION_CALENDAR_REFRESH.md` (14 days, next-year page)
- Test: `tests/runner/test_weekly_releases_runner.py`

**Interfaces:**
- Consumes everything above.
- Produces `_build_weekly(fetch: bool, today: pd.Timestamp, results: dict) -> dict | None` in `daily.py`.
  - It runs after the Fed monitor.
  - It calls `refresh_store(fetch=fetch)`, `fetch_week(...)`, `build_week_view(...)` and `save_snapshot(...)`. The snapshot is saved only when `fetch` is true and the run date is today.
  - It appends the store's `coverage_warnings` to `results['fed']['warnings']`, or to a new `results['calendar']` with a `warnings` list if Fed is absent.
  - Any exception: log it, return None, and add one warning line.
  - The view is passed to `render_dashboard(..., weekly_releases=view)` for both the archive and the email HTML.
- `daily.yml`: add `data/processed/release_calendar.json`, `data/processed/release_calendar_receipts/` and `data/processed/weekly_releases_state.json` to both force-add blocks, with the same `if [ -f/-d ]` guards. Nasdaq caches are not committed; they travel with the cache only.

- [ ] **Step 1: Write the failing tests.**

```python
def test_build_weekly_failure_never_raises(monkeypatch): ...  # refresh_store raises → None + warning
def test_no_fetch_does_not_write_snapshot(tmp_path, monkeypatch): ...
def test_workflow_force_adds_new_calendar_paths():
    text = Path('.github/workflows/daily.yml').read_text()
    for p in ('release_calendar.json','release_calendar_receipts/','weekly_releases_state.json'):
        assert text.count(p) >= 2
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement and update the docs.
- [ ] **Step 4:** Run the full suite: `python3 -m pytest -q`. Expected: all pass, with no new warnings. Then run `python3 src/runner/daily.py --no-fetch` as a smoke test. If the stale local bundle blocks GDP, the run may be degraded, but it must render the weekly block from the cached or empty state.
- [ ] **Step 5:** Commit: `git commit -m "Wire release calendar and weekly releases into the daily run"`.
