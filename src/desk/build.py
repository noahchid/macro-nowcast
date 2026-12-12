"""Release desk build: records for the CPI and FOMC events near ``now``, then the static site.

``build_desk`` is the one entry point (the daily runner's ``_build_desk`` and
``python -m desk.build``). For each kind it takes the events within ``WINDOW_DAYS`` of today (ET),
builds and merges the preview (daily mode, before the release) and the review (after the release,
while anything is pending, for up to seven days), saves changed records when ``save`` (callers pass
it only in CI, see ``ci_save_allowed``) and renders the site from every saved record plus this
run's. A replay (past run date) skips the previews and the render. A CPI review whose record has
no frozen preview takes the labelled month-end "ours" (``ours_basis: 'month-end'``).

Inputs: the release-to-release CPI nowcast (``results['inflation']['release_nowcast']``), the
inflation release calendar, Nasdaq consensus and actuals (``shared.release_calendar.nasdaq``),
FRED CPI levels (``official_values``), BLS series and catalog (``desk.bls``), the daily HF frames,
``fed_decision_history.json``, the Fed monitor's decision days and target series.

``backfill`` (``python -m desk.build --backfill N``) is the one-off launch command: reviews for
the last N released CPI references and the last N FOMC decisions, flagged ``backfilled`` and
without previews. CPI "ours" is the month-end row of ``inflation_daily_nowcast_history.csv``
(``ours_basis: 'month-end'``); old Nasdaq pages come from the cache only. Existing record files,
readable or not, are never overwritten. Backfill needs ``BLS_API_KEY`` and renders the site.

Privacy: records hold Nasdaq consensus. The build prints one ``<stage> failed: <ExceptionType>``
line per failed stage and one line of counts, nothing else;
notices are fixed strings with no values. A failure in one kind and stage becomes one notice
("Release desk: CPI review unavailable") and leaves that event's saved record as it was. A record
file that exists but does not load is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from desk.records import (DESK_DIR, ET, REVIEW_WINDOW, load_all, load_record, merge_preview,
                          merge_review, new_record, save_record)
from shared.paths import DATA_PROC, ROOT

RESULTS = ROOT / 'results'
SITE_DIR = RESULTS / 'desk_site'
WINDOW_DAYS = 7
DETAIL_YEARS = 6            # BLS detail for a review: reference year - 6 .. reference year
PREVIEW_YEARS = 2           # item levels for a preview: t-13 at most
SA_PREFIX, NSA_PREFIX = 'CUSR0000', 'CUUR0000'
CPI_ROWS = {'cpi': 'headline', 'core_cpi': 'core'}     # weekly release-list ids -> scoreboard rows
OFFLINE_AGE = timedelta(days=3650)
LABELS = {'cpi': 'CPI', 'fomc': 'FOMC'}
MODES = ('daily', 'evening')
RATE_LOOKAHEAD_DAYS = 7     # the target-rate series is read as of a week after a meeting
MONTH_END_HISTORY = 'inflation_daily_nowcast_history.csv'
MONTH_END_FIELDS = {'headline_yoy': 'headline', 'core_yoy': 'core'}   # stored y/y only; no m/m column


def _offline(*args, **kwargs):
    """BLS getter for runs without fetching: anything not already cached is unavailable."""
    from desk.bls import BLSError
    raise BLSError('offline run')


def _dump(record: dict) -> str:
    return json.dumps(record, sort_keys=True, default=str)


def _et_day(iso) -> date | None:
    try:
        at = datetime.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return None
    return (at if at.tzinfo else at.replace(tzinfo=ET)).astimezone(ET).date()


def _review_open(record: dict, now: datetime) -> bool:
    """Mirrors ``merge_review``: inside the seven-day window and not closed (nothing pending)."""
    at = datetime.fromisoformat(record['release_at'])
    if not at <= now <= at + REVIEW_WINDOW:
        return False
    review = record.get('review')
    return review is None or 'pending' not in review or bool(review['pending'])


def _carry_forward(old, new: dict) -> dict:
    """Keep sections an earlier run filled when this run could not fill them.

    ``merge_review`` replaces the whole review while anything is pending, so a temporary outage
    (BLS, FRED, Nasdaq) on a later run would otherwise erase detail already shown. A section is
    carried when this run lists it as pending and the existing review has it (not None, not in
    its own ``pending``); ``pending`` drops the carried sections.
    """
    if not isinstance(old, dict):
        return new
    old_pending = set(old.get('pending') or [])
    carried = [s for s in new.get('pending') or []
               if s not in old_pending and old.get(s) is not None]
    if not carried:
        return new
    return new | {s: old[s] for s in carried} | {'pending': [s for s in new['pending'] if s not in carried]}


def month_end_ours(path: Path, reference: str, release_at: datetime) -> dict:
    """Scoreboard "ours" for a CPI event without a preview: the last stored daily-nowcast row
    for the reference month (``target_month``) dated before the release.

    Only the stored y/y nowcasts (``headline``, ``core``); m/m and anything missing stay None,
    never reconstructed. An absent or unreadable history gives all None.
    """
    out = {f'{agg}_{m}': None for agg in ('headline', 'core') for m in ('mom', 'yoy')}
    try:
        frame = pd.read_csv(path, usecols=lambda c: c in {'date', 'target_month', *MONTH_END_FIELDS.values()})
        dates = pd.to_datetime(frame['date'], errors='coerce')
        months = pd.to_datetime(frame['target_month'], errors='coerce').dt.to_period('M')
        keep = (months == pd.Period(reference, 'M')) & (dates.dt.date < release_at.astimezone(ET).date())
        rows = frame[keep].assign(_d=dates[keep]).sort_values('_d', kind='stable')
    except Exception:
        return out
    if rows.empty:
        return out
    row = rows.iloc[-1]
    for field, column in MONTH_END_FIELDS.items():
        value = pd.to_numeric(row.get(column), errors='coerce')
        out[field] = float(value) if pd.notna(value) else None
    return out


def _with_ours(review: dict, ours: dict) -> dict:
    """The CPI review with the scoreboard's ``ours`` (and ``miss_ours``) taken from ``ours``."""
    scoreboard = {}
    for agg, cells in (review.get('scoreboard') or {}).items():
        scoreboard[agg] = {}
        for m, cell in cells.items():
            value, actual = ours.get(f'{agg}_{m}'), cell.get('actual')
            scoreboard[agg][m] = cell | {'ours': value, 'miss_ours': None if value is None or actual is None
                                         else value - actual}
    return review | {'scoreboard': scoreboard}


class _Run:
    """One build: inputs read lazily (once each), records touched, notices."""

    def __init__(self, now: datetime, *, release_nowcast, fetch: bool, mode: str, root: Path, data_dir: Path):
        self.now, self.today = now, now.astimezone(ET).date()
        self.release_nowcast, self.fetch, self.mode = release_nowcast, fetch, mode
        self.nasdaq_fetch = fetch            # backfill: old Nasdaq pages from the cache only
        self.root, self.data_dir = Path(root), Path(data_dir)
        self.records: dict[tuple, dict] = {}
        self.loaded: dict[tuple, str | None] = {}
        self.created: dict[tuple, str] = {}      # new records as created (unfilled ones are never saved)
        self.unreadable: set[tuple] = set()
        self.events: set[tuple] = set()
        self.notices: list[str] = []
        self._weeks: dict[date, list] = {}
        self._cache: dict[str, object] = {}
        self._tmp = None

    def notice(self, text: str) -> None:
        if text not in self.notices:
            self.notices.append(text)

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()

    # ── records ──
    def record(self, kind: str, event_id: str, title: str, reference: str, release_at: datetime) -> dict | None:
        key = (kind, event_id)
        self.events.add(key)
        if key in self.records:
            return self.records[key]
        if key in self.unreadable:
            return None
        rec = load_record(kind, event_id, self.root)
        if rec is None:
            if (self.root / kind / f'{event_id}.json').exists():   # corrupt: keep the file as it is
                self.unreadable.add(key)
                self.notice(f'Release desk: {LABELS[kind]} record unreadable; left unchanged')
                return None
            rec = new_record(kind, event_id, title, reference, release_at)
            self.loaded[key] = None
            self.created[key] = _dump(rec)
        else:
            self.loaded[key] = _dump(rec)
        self.records[key] = rec
        return rec

    def save(self) -> int:
        saved = 0
        for key, rec in self.records.items():
            if self.loaded.get(key) is not None and _dump(rec) == self.loaded[key]:
                continue
            if key in self.created and _dump(rec) == self.created[key]:   # e.g. its stage failed
                continue
            try:
                save_record(rec, self.root)
                saved += 1
            except Exception:
                self.notice('Release desk: records could not be saved')
        return saved

    def all_records(self) -> list[dict]:
        out = {(r.get('kind'), r.get('event_id')): r for r in load_all(self.root) if isinstance(r, dict)}
        out.update(self.records)
        return list(out.values())

    # ── shared inputs ──
    def _once(self, name, load):
        if name not in self._cache:
            self._cache[name] = load()
        return self._cache[name]

    def release_list(self) -> list[dict]:
        from shared.release_calendar import nasdaq
        return self._once('release_list', nasdaq.load_release_list)

    def nasdaq_rows(self, day: date) -> list[dict]:
        """Nasdaq rows dated ``day`` (ET). The evening run reads Nasdaq afresh into a temporary
        cache: the shared cache already holds today's listing from the morning, before 2pm."""
        from shared.release_calendar import nasdaq
        monday = day - timedelta(days=day.weekday())
        if monday not in self._weeks:
            if self.mode == 'evening' and self.nasdaq_fetch:
                self._tmp = self._tmp or tempfile.TemporaryDirectory(prefix='desk_nasdaq_')
                cache_dir = Path(self._tmp.name)
            else:
                cache_dir = self.data_dir / 'nasdaq_calendar'
            rows, _ = nasdaq.fetch_week(monday, fetch=self.nasdaq_fetch, cache_dir=cache_dir)
            self._weeks[monday] = rows or []
        return [r for r in self._weeks[monday] if r.get('et_date') == day.isoformat()]

    def nasdaq_matched(self, day: date) -> dict[str, dict]:
        from shared.release_calendar.nasdaq import match_rows
        return match_rows(self.nasdaq_rows(day), self.release_list())

    def levels(self) -> dict:
        def load():
            from shared.release_calendar.official_values import fetch_official
            entries = [e for e in self.release_list() if e.get('id') in CPI_ROWS]
            values, _ = fetch_official(entries, fetch=self.fetch, today=self.today,
                                       cache_path=self.data_dir / 'weekly_releases_fred.json')
            return values or {}
        return self._once('levels', load)

    def month_end_ours(self, reference: str, release_at: datetime) -> dict:
        return month_end_ours(self.data_dir / MONTH_END_HISTORY, reference, release_at)

    def fed_history(self) -> list[dict]:
        def load():
            path = self.data_dir / 'fed_decision_history.json'
            return json.loads(path.read_text()) if path.exists() else []
        return self._once('fed_history', load)

    def rates(self, day: date | None = None):
        """Target-range upper bound series (``fed.live``) as of ``day`` (default today), or None.

        ``load_series`` drops a series whose last value is over a week older than ``day``, so a past
        meeting reads it as of shortly after the meeting rather than today.
        """
        day = day or self.today

        def load():
            try:
                from fed.live import load_series
                return load_series(self.data_dir, day)[0]['rate']
            except Exception:
                return None
        return self._once(f'rates:{day.isoformat()}', load)

    def current_upper(self, meeting: date) -> float | None:
        """Target-range upper bound in effect before ``meeting`` (None when unavailable)."""
        try:
            rates = self.rates()
            before = rates[rates.index < pd.Timestamp(meeting)].dropna()
            return float(before.iloc[-1]) if len(before) else None
        except Exception:
            return None

    def rate_decision(self, meeting: date) -> str | None:
        """The decision as the target-rate move (lowest-priority source), or None."""
        from desk.kinds.fomc import rate_decision
        try:
            return rate_decision(self.rates(min(meeting + timedelta(days=RATE_LOOKAHEAD_DAYS), self.today)), meeting)
        except Exception:
            return None

    def hf_frames(self) -> tuple:
        def load():
            daily = monthly = None
            path = self.data_dir / 'inflation_daily_hf.parquet'
            try:
                daily = pd.read_parquet(path) if path.exists() else None
            except Exception:
                daily = None
            path = self.data_dir / 'inflation_monthly.csv'
            try:
                monthly = pd.read_csv(path, index_col='date', parse_dates=True) if path.exists() else None
            except Exception:
                monthly = None
            return daily, monthly
        return self._once('hf_frames', load)

    # ── BLS ──
    def _bls_kwargs(self, max_age: timedelta | None) -> dict:
        kw = {'cache_dir': self.data_dir / 'bls_cpi'}
        if not self.fetch:
            kw.update(get=_offline, max_age=OFFLINE_AGE)
        elif max_age is not None:
            kw['max_age'] = max_age
        return kw

    def _bls_failed(self) -> None:
        if self.fetch:                       # offline runs without a cache are expected, not an outage
            self.notice('Release desk: BLS data unavailable')

    def bls_series(self, codes: list[str], prefix: str, start: int, end: int,
                   max_age: timedelta | None = None) -> dict | None:
        """``{code: Series}`` for BLS ``prefix + code`` ids; None when BLS fails."""
        from desk import bls
        try:
            out = bls.fetch_series([prefix + c for c in codes], start_year=start, end_year=end,
                                   **self._bls_kwargs(max_age))
        except bls.BLSError:
            self._bls_failed()
            return None
        return {sid[len(prefix):]: s for sid, s in out.items()}

    def cpi_detail(self, reference: str, release_day: bool) -> tuple[dict | None, tuple | None]:
        """``(detail, (sa, nsa))`` for the reference month, or ``(None, None)`` when BLS cannot
        supply it yet (outage, or the month is not posted). All catalog SA ids, NSA for the rest."""
        from desk import bls
        from desk.cpi_detail import build_detail
        year = int(reference[:4])
        max_age = timedelta(0) if release_day else None      # the 6h cache could hide the new print
        try:
            catalog = bls.load_catalog(get=None if self.fetch else _offline,
                                       cache_dir=self.data_dir / 'bls_cpi', year=year - 1)
        except bls.BLSError:
            self._bls_failed()
            return None, None
        codes = list(dict.fromkeys(ln['code'] for ln in catalog))
        sa = self.bls_series(codes, SA_PREFIX, year - DETAIL_YEARS, year, max_age)
        if sa is None:
            return None, None
        missing = [c for c in codes if c not in sa]
        nsa = self.bls_series(missing, NSA_PREFIX, year - DETAIL_YEARS, year, max_age) if missing else {}
        if nsa is None:
            return None, None
        detail = build_detail(sa, nsa, catalog, reference)
        if 'SA0' not in detail:                                   # reference month not posted yet
            return None, None
        return detail, (sa, nsa)


# ── CPI ──────────────────────────────────────────────────────────────────────

def _cpi_events(run: _Run, cpi) -> list[tuple[str, datetime]]:
    from inflation.data import release_calendar
    events = release_calendar.load_state()['sources']['cpi']['events']
    return cpi.events(events, run.today, WINDOW_DAYS)


def _cpi_nasdaq(run: _Run, release_at: datetime) -> tuple[dict, dict]:
    """``(consensus, actual)`` m/m dicts from Nasdaq's CPI rows on the release day."""
    from shared.release_calendar.nasdaq import parse_value
    matched = run.nasdaq_matched(release_at.astimezone(ET).date())
    consensus, actual = {}, {}
    for rid, agg in CPI_ROWS.items():
        row = matched.get(rid)
        if row:
            consensus[f'{agg}_mom'] = parse_value(row.get('consensus'))
            actual[f'{agg}_mom'] = parse_value(row.get('actual'))
    return consensus, actual


def _cpi_preview(run: _Run) -> None:
    import desk.kinds.cpi as cpi
    for ref, at in _cpi_events(run, cpi):
        if run.now >= at:
            continue
        nowcast = run.release_nowcast
        if not isinstance(nowcast, dict) or nowcast.get('reference') != ref:
            raise LookupError('no release-to-release nowcast for this event')
        rec = run.record(cpi.KIND, cpi.event_id(ref), cpi.title(ref), ref, at)
        if rec is None:
            continue
        year = int(ref[:4])
        codes = sorted(set(cpi.ITEM_BLS_CODE.values()) | set(cpi.AGG_CODES.values()))
        series = run.bls_series(codes, SA_PREFIX, year - PREVIEW_YEARS, year) or {}
        consensus, _ = _cpi_nasdaq(run, at)
        daily, monthly = run.hf_frames()
        hf = cpi.hf_inputs(cpi.load_hf_inputs(), daily, monthly, ref)
        # merge_preview replaces today's entry; passing it too would put it in the path twice
        history = [h for h in rec.get('preview_history', []) if _et_day(h.get('as_of')) != run.today]
        preview = cpi.build_preview(ref, nowcast, cpi.load_item_meta(), cpi.item_context(series, ref),
                                    consensus, hf, history)
        merge_preview(rec, preview, run.now)


def _cpi_review(run: _Run) -> None:
    import desk.kinds.cpi as cpi
    for ref, at in _cpi_events(run, cpi):
        if run.now < at:
            continue
        rec = run.record(cpi.KIND, cpi.event_id(ref), cpi.title(ref), ref, at)
        if rec is None or not _review_open(rec, run.now):
            continue
        release_at = datetime.fromisoformat(rec['release_at'])
        detail, history = run.cpi_detail(ref, release_day=run.today == release_at.astimezone(ET).date())
        consensus, nasdaq_actual = _cpi_nasdaq(run, release_at)
        actuals = cpi.actuals_from_levels(run.levels(), ref, nasdaq_actual)
        review = cpi.build_review(ref, rec, detail, history, consensus, actuals, run.fed_history(),
                                  release_at, cpi.load_lines(), cpi.load_watchlist())
        if rec.get('preview') is None:      # backfilled, or first built after the print: no frozen "ours"
            rec['ours_basis'] = 'month-end'
            review = _with_ours(review, run.month_end_ours(ref, release_at))
        merge_review(rec, _carry_forward(rec.get('review'), review), run.now)


# ── FOMC ─────────────────────────────────────────────────────────────────────

def _meetings(run: _Run) -> list[date]:
    from fed.monitor import decision_days
    return [d for d in decision_days(today=run.today) if abs((d - run.today).days) <= WINDOW_DAYS]


def _fomc_preview(run: _Run) -> None:
    import desk.kinds.fomc as fomc
    for meeting in _meetings(run):
        at = fomc.release_at(meeting)
        if run.now >= at:
            continue
        rec = run.record(fomc.KIND, fomc.event_id(meeting), fomc.title(meeting), meeting.isoformat(), at)
        if rec is None:
            continue
        preview = fomc.build_preview(meeting, run.fed_history(), run.current_upper(meeting))
        if preview is None:
            continue
        snapshot = {name: {'call': v.get('call'), 'probabilities': v.get('probabilities')}
                    for name, v in preview['views'].items()}
        merge_preview(rec, preview | {'snapshot': snapshot}, run.now)


def _fomc_review(run: _Run) -> None:
    import desk.kinds.fomc as fomc
    for meeting in _meetings(run):
        at = fomc.release_at(meeting)
        if run.now < at:
            continue
        rec = run.record(fomc.KIND, fomc.event_id(meeting), fomc.title(meeting), meeting.isoformat(), at)
        if rec is None or not _review_open(rec, run.now):
            continue
        row = run.nasdaq_matched(meeting).get('fomc')
        # A stale or missing Nasdaq read keeps the decision an earlier run filled (the decision
        # itself never changes); build_review then recomputes pending from it and the postmortem.
        decision = (row or {}).get('actual') or (rec.get('review') or {}).get('decision')
        review = fomc.build_review(meeting, run.fed_history(), decision, rate_decision=run.rate_decision(meeting))
        merge_review(rec, review, run.now)


STAGES = {'daily': (('CPI preview', _cpi_preview), ('CPI review', _cpi_review),
                    ('FOMC preview', _fomc_preview), ('FOMC review', _fomc_review)),
          'evening': (('FOMC review', _fomc_review),)}


def ci_save_allowed() -> bool:
    """Records are saved only in CI (GitHub Actions): a local save followed by a private-data push
    would overwrite CI's records, and a frozen preview cannot be rebuilt. ``--save`` overrides."""
    return os.environ.get('GITHUB_ACTIONS') == 'true'


def _render(run: _Run, site_dir: Path, now: datetime) -> None:
    try:
        from desk import render
        render.render_site(run.all_records(), Path(site_dir), now)
    except Exception:
        run.notice('Release desk: site render unavailable')


def build_desk(now: datetime, *, results: dict | None, release_nowcast: dict | None, fetch: bool,
               save: bool, mode: str = 'daily', replay: bool = False, root: Path = DESK_DIR,
               site_dir: Path = SITE_DIR, data_dir: Path = DATA_PROC) -> list[str]:
    """Build, merge and (when ``save``) save the records near ``now``; render the site. Returns notices.

    ``mode='evening'`` builds FOMC reviews only (Nasdaq decision), with no inflation or BLS inputs.
    ``replay`` (a past run date) skips the preview stages and the render: a replay has neither
    the inputs of that day nor any business replacing today's site.
    ``release_nowcast`` falls back to ``results['inflation']['release_nowcast']``. Prints one
    ``[desk] <stage> failed: <ExceptionType>`` line per failed stage, then only
    ``[desk] N events, M saved, K notices``.
    """
    if mode not in MODES:
        raise ValueError(f'unknown desk mode: {mode}')
    if release_nowcast is None and isinstance(results, dict) and isinstance(results.get('inflation'), dict):
        release_nowcast = results['inflation'].get('release_nowcast')
    run = _Run(now, release_nowcast=release_nowcast, fetch=fetch, mode=mode, root=root, data_dir=data_dir)
    saved = 0
    try:
        for label, stage in STAGES[mode]:
            if replay and 'preview' in label:
                continue
            try:
                stage(run)
            except Exception as exc:
                # Type only: a message could carry record values into the public CI log.
                print(f'[desk] {label} failed: {type(exc).__name__}', flush=True)
                run.notice(f'Release desk: {label} unavailable')
        if save:
            saved = run.save()
        if not replay:
            _render(run, site_dir, now)
    finally:
        run.close()
    print(f'[desk] {len(run.events)} events, {saved} saved, {len(run.notices)} notices', flush=True)
    return list(run.notices)


# ── launch backfill ──────────────────────────────────────────────────────────

def _backfill_record(run: _Run, kind: str, event_id: str, title: str, reference: str,
                     release_at: datetime) -> dict | None:
    """A new review-only record, or None when a file for the event already exists (readable or not)."""
    run.events.add((kind, event_id))
    if (run.root / kind / f'{event_id}.json').exists():
        if load_record(kind, event_id, run.root) is None:
            run.notice(f'Release desk: {LABELS[kind]} record unreadable; left unchanged')
        return None
    return new_record(kind, event_id, title, reference, release_at) | {'backfilled': True}


def _keep(run: _Run, rec: dict, review: dict) -> None:
    """Direct assignment, not ``merge_review``: its seven-day window is for live runs.

    Past its seven-day review window no later run fills what is still missing, so those sections
    move from ``pending`` to ``unavailable``. An event still inside the window keeps ``pending``:
    an empty list would close the review and stop the live runs from filling it.
    """
    rec['review'] = review | {'updated_at': run.now.isoformat()}
    if run.now > datetime.fromisoformat(rec['release_at']) + REVIEW_WINDOW:
        rec['review'] |= {'pending': [], 'unavailable': list(review.get('pending') or [])}
    key = (rec['kind'], rec['event_id'])
    run.records[key], run.loaded[key] = rec, None


def _backfill_cpi(run: _Run, n: int) -> None:
    import desk.kinds.cpi as cpi
    from inflation.data import release_calendar
    events = release_calendar.load_state()['sources']['cpi']['events']
    # Only references with a release on the calendar (the 2025-10 CPI was never published).
    released = sorted((e for e in ((ref, datetime.fromisoformat(iso)) for ref, iso in events.items() if iso)
                       if e[1] <= run.now), key=lambda e: e[1])
    for ref, at in released[-n:] if n > 0 else []:
        try:
            rec = _backfill_record(run, cpi.KIND, cpi.event_id(ref), cpi.title(ref), ref, at)
            if rec is None:
                continue
            detail, history = run.cpi_detail(ref, release_day=False)
            consensus, nasdaq_actual = _cpi_nasdaq(run, at)
            actuals = cpi.actuals_from_levels(run.levels(), ref, nasdaq_actual)
            review = cpi.build_review(ref, rec, detail, history, consensus, actuals, run.fed_history(), at,
                                      cpi.load_lines(), cpi.load_watchlist())
            rec['ours_basis'] = 'month-end'
            _keep(run, rec, _with_ours(review, run.month_end_ours(ref, at)))
        except Exception:
            run.notice('Release desk: CPI backfill unavailable')


def _backfill_fomc(run: _Run, n: int) -> None:
    import desk.kinds.fomc as fomc
    from fed.monitor import decision_days
    past = [d for d in decision_days(today=run.today) if fomc.release_at(d) <= run.now]
    for meeting in past[-n:] if n > 0 else []:
        try:
            rec = _backfill_record(run, fomc.KIND, fomc.event_id(meeting), fomc.title(meeting),
                                   meeting.isoformat(), fomc.release_at(meeting))
            if rec is None:
                continue
            # cached Nasdaq page only; else the postmortem's move; else the target-rate change
            row = run.nasdaq_matched(meeting).get('fomc')
            _keep(run, rec, fomc.build_review(meeting, run.fed_history(), (row or {}).get('actual'),
                                              rate_decision=run.rate_decision(meeting)))
        except Exception:
            run.notice('Release desk: FOMC backfill unavailable')


def backfill(n: int, now: datetime, *, fetch: bool = True, save: bool = True, root: Path = DESK_DIR,
             site_dir: Path = SITE_DIR, data_dir: Path = DATA_PROC) -> list[str]:
    """Reviews for the last ``n`` CPI references released by ``now`` and the last ``n`` FOMC decisions.

    Records get ``backfilled: True`` and no preview; existing files are never overwritten (an
    unreadable one is skipped with a notice). BLS and FRED are fetched when ``fetch``; Nasdaq
    pages come from the cache only. Saves the new records when ``save``, renders the site from
    every saved record plus the new ones, returns notices and prints one
    ``[desk] <stage> failed: <ExceptionType>`` line per failed stage, then only
    ``[desk] backfill: N events, M saved, K notices``.
    """
    run = _Run(now, release_nowcast=None, fetch=fetch, mode='daily', root=root, data_dir=data_dir)
    run.nasdaq_fetch = False
    saved = 0
    try:
        for label, stage in (('CPI', _backfill_cpi), ('FOMC', _backfill_fomc)):
            try:
                stage(run, n)
            except Exception as exc:
                print(f'[desk] {label} backfill failed: {type(exc).__name__}', flush=True)
                run.notice(f'Release desk: {label} backfill unavailable')
        if save:
            saved = run.save()
        _render(run, site_dir, now)
    finally:
        run.close()
    print(f'[desk] backfill: {len(run.events)} events, {saved} saved, {len(run.notices)} notices', flush=True)
    return list(run.notices)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Build the release desk records and site.')
    parser.add_argument('--evening', action='store_true', help='FOMC reviews only (Nasdaq decision)')
    parser.add_argument('--no-fetch', action='store_true', help='cached data only; records are not saved')
    parser.add_argument('--save', action='store_true',
                        help='save records outside CI (normally only CI saves; see docs/OPERATIONS.md)')
    parser.add_argument('--backfill', type=int, metavar='N',
                        help='one-off: reviews for the last N CPI releases and FOMC decisions (no previews)')
    args = parser.parse_args(argv)
    if args.backfill is not None and (args.no_fetch or args.evening):
        # backfilled records are never overwritten, so they are built from fresh BLS/FRED data
        parser.error('--backfill fetches and saves; it cannot be combined with --no-fetch or --evening')
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env')
    except ImportError:
        pass
    save = ci_save_allowed() or args.save
    if args.backfill is not None:
        if not os.environ.get('BLS_API_KEY', '').strip():
            # without a key BLS serves 25 series per request; a backfilled review is never rebuilt
            print('[desk] backfill needs BLS_API_KEY; nothing built', file=sys.stderr, flush=True)
            return 2
        backfill(args.backfill, datetime.now(ET), fetch=True, save=save)
        return 0
    build_desk(datetime.now(ET), results=None, release_nowcast=None, fetch=not args.no_fetch,
               save=save and not args.no_fetch, mode='evening' if args.evening else 'daily')
    return 0


if __name__ == '__main__':
    sys.exit(main())
