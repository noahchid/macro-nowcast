"""Static site renderer for the release desk: tables and numbers only, no JavaScript.

Writes ``index.html``, one ``{event_id}.html`` per record, ``archive.html`` and ``style.css``.
Every value passes through ``html.escape``; a missing value renders as an em dash.
Formats: m/m and y/y 2 decimals with sign, bp 1 decimal with sign, probabilities whole percents.
HF check ``agrees``: True "▲ agrees", False "▼ disagrees", None "—".
Dates and times are America/New_York.
"""
from __future__ import annotations

import shutil
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

from desk.records import ET

DASH = '—'
STATIC = Path(__file__).resolve().parent / 'static'
KIND_NAMES = {'cpi': 'CPI', 'fomc': 'FOMC'}
FIELD_NAMES = (('headline_mom', 'Headline m/m'), ('core_mom', 'Core m/m'),
               ('headline_yoy', 'Headline y/y'), ('core_yoy', 'Core y/y'))


# ── formatting ───────────────────────────────────────────────────────────────

def _e(value) -> str:
    return escape(str(value))


def _num(x, nd=2, sign=True, suffix=''):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x:
        return DASH
    return f'{x:+.{nd}f}{suffix}' if sign else f'{x:.{nd}f}{suffix}'


def _pct(x):
    return DASH if not isinstance(x, (int, float)) or isinstance(x, bool) or x != x else f'{x * 100:.0f}%'


def _text(x):
    return DASH if x is None or x == '' else _e(x)


def _at(iso, fmt='%Y-%m-%d %H:%M'):
    if not iso:
        return DASH
    at = datetime.fromisoformat(iso)
    at = at.astimezone(ET) if at.tzinfo else at.replace(tzinfo=ET)
    return at.strftime(fmt) + ' ET'


def _clock(at: datetime) -> str:
    at = at.astimezone(ET)
    return f'{at.hour % 12 or 12}:{at.minute:02d}'


def _table(header, rows, caption=None) -> str:
    """``header`` and each row are lists of already-escaped cell strings."""
    cap = f'<caption>{caption}</caption>' if caption else ''
    head = ''.join(f'<th>{h}</th>' for h in header)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _page(title: str, body: str) -> str:
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{_e(title)}</title><link rel="stylesheet" href="style.css"></head><body>'
            '<nav><a href="index.html">This week</a><a href="archive.html">Archive</a></nav>'
            f'<h1>{_e(title)}</h1>{body}</body></html>\n')


# ── CPI sections ─────────────────────────────────────────────────────────────

def _cpi_preview(p: dict, record: dict) -> str:
    sb = p.get('scoreboard') or {}
    rows = []
    for agg in ('headline', 'core'):
        for m, name in (('mom', 'm/m'), ('yoy', 'y/y')):
            c = (sb.get(agg) or {}).get(m) or {}
            rows.append([f'{agg.title()} {name}', _num(c.get('ours')), _num(c.get('consensus')), _num(c.get('last'))])
    basis = f' (ours basis: {_e(record["ours_basis"])})' if record.get('ours_basis') else ''
    out = [_table(['', 'Ours', 'Consensus', 'Last'], rows, f'Scoreboard{basis}')]
    rows = [[_text(d.get('label')), _text(d.get('group')), _num(d.get('weight') and d['weight'] * 100, 1, False, '%'),
             _num(d.get('ours_yoy')), _num(d.get('ours_mom')), _num(d.get('last_mom')),
             _num(d.get('contrib_change_pp'))] for d in p.get('drivers') or []]
    out.append(_table(['Item', 'Group', 'Weight', 'Ours y/y', 'Ours m/m', 'Last m/m', 'Δ contrib pp'], rows, 'Drivers'))
    marks = {True: '▲ agrees', False: '▼ disagrees'}
    rows = [[_text(h.get('label')), _text(h.get('source')),
             _num(h.get('input_change_pct'), 2, True, '' if h.get('unit') is None else _e(h['unit'])),
             _num(h.get('item_ours_mom')), _num(h.get('item_3m_avg_mom')), marks.get(h.get('agrees'), DASH)]
            for h in p.get('hf_check') or []]
    out.append(_table(['Input', 'Source', 'Input change', 'Item ours m/m', 'Item 3m avg m/m', 'HF check'], rows,
                      'High-frequency check'))
    pts = (p.get('path') or {}).get('points') or []
    rows = [[_at(pt.get('as_of')) if pt.get('as_of') else 'This run', _text(pt.get('source'))]
            + [_num(pt.get(f)) for f, _ in FIELD_NAMES] for pt in pts]
    out.append(_table(['As of', 'Source'] + [n for _, n in FIELD_NAMES], rows, 'Nowcast path'))
    return ''.join(out)


def _cpi_scoreboard(sb: dict, basis: str = '') -> str:
    rows = []
    for agg in ('headline', 'core'):
        for m, name in (('mom', 'm/m'), ('yoy', 'y/y')):
            c = (sb.get(agg) or {}).get(m) or {}
            rows.append([f'{agg.title()} {name}', _num(c.get('actual')), 'SA', _num(c.get('ours')),
                         _num(c.get('miss_ours')), _num(c.get('consensus')), _num(c.get('miss_consensus'))])
    return _table(['', 'Actual', 'Basis', 'Ours', 'Miss (ours)', 'Consensus', 'Miss (consensus)'], rows,
                  f'Scoreboard{basis}')


def _mom_cell(mom, sa) -> str:
    return _num(mom) + ('<span class="tag">NSA</span>' if sa is False else '')


def _lines(rows, caption) -> str:
    if rows is None:
        return ''
    body = [[_text(r.get('label')), _mom_cell(r.get('mom'), r.get('sa')), _num(r.get('yoy')),
             _num(r.get('m3_ann')), _num(r.get('weight'), 2, False), _num(r.get('contrib_bp'), 1)] for r in rows]
    return _table(['Line', 'm/m', 'y/y', '3m ann.', 'Weight', 'Contrib bp'], body, caption)


def _unusual(u) -> str:
    if u is None:
        return ''
    out = []
    for key, caption in (('core', 'Unusual core moves'), ('outside_core', 'Unusual moves outside core'),
                         ('core_contributors', 'Largest core contributors'),
                         ('core_change_contributors', 'Largest changes in core contribution')):
        rows = [[_text(e.get('name')) + (f' <span class="note">(in {_e(e["parent_name"])})</span>'
                                          if e.get('parent_name') else ''),
                 _mom_cell(e.get('mom'), e.get('sa')), _num(e.get('yoy')), _num(e.get('z'), 1),
                 _num(e.get('contrib_core_bp'), 1), _num(e.get('contrib_bp'), 1), _num(e.get('change_bp'), 1),
                 _text(e.get('note'))]
                for e in u.get(key) or []]
        out.append(_table(['Line', 'm/m', 'y/y', 'z', 'Core contrib bp', 'Headline contrib bp', 'Change bp', 'Note'], rows, caption))
    return ''.join(out)


def _fed_entry(label, e) -> list[str]:
    if not e:
        return [label] + [DASH] * 7
    p = e.get('probabilities') or {}
    return [label, _text(e.get('meeting_date')), _at(e.get('generated_at')), _pct(p.get('cut')),
            _pct(p.get('hold')), _pct(p.get('hike')), _num(e.get('expected_bps'), 1), _text(e.get('call'))]


def _cpi_fed(fed) -> str:
    fed = fed or {}
    rows = [_fed_entry(label, fed.get(key)) for label, key in
            (('Market before', 'market_before'), ('Market after', 'market_after'),
             ('Model before', 'model_before'), ('Model after', 'model_after'))]
    return _table(['', 'Meeting', 'Generated', 'Cut', 'Hold', 'Hike', 'Expected bp', 'Call'], rows,
                  'Next-meeting odds before and after')


def _cpi_review(r: dict, record: dict) -> str:
    basis = f' (ours basis: {_e(record["ours_basis"])})' if record.get('ours_basis') else ''
    out = [_cpi_scoreboard(r.get('scoreboard') or {}, basis), _lines(r.get('fixed_lines'), 'Fixed lines')]
    if r.get('miss_by_category') is not None:
        rows = [[_text(m.get('label')), _text(m.get('group')), _num(m.get('weight') and m['weight'] * 100, 1, False, '%'),
                 _num(m.get('ours_yoy')), _num(m.get('actual_yoy')), _num(m.get('miss_pp'))]
                for m in r['miss_by_category']]
        out.append(_table(['Item', 'Group', 'Weight', 'Ours y/y', 'Actual y/y', 'Miss pp'], rows, 'Miss by category'))
    out += [_unusual(r.get('unusual')), _lines(r.get('watchlist'), 'Watchlist'), _cpi_fed(r.get('fed'))]
    return ''.join(out)


# ── FOMC sections ────────────────────────────────────────────────────────────

def _fomc_preview(p: dict) -> str:
    rows = [[_text(v.get('label')), _text(v.get('call')), *(_pct((v.get('probabilities') or {}).get(k))
                                                           for k in ('cut', 'hold', 'hike'))]
            for v in (p.get('views') or {}).values()]
    return (f'<p>Current range: {_text(p.get("current_range"))}</p>'
            + _table(['View', 'Call', 'Cut', 'Hold', 'Hike'], rows, 'Next-meeting probabilities'))


def _fomc_review(r: dict) -> str:
    out = [f'<p>Decision: {_text(r.get("decision"))}</p>']
    pm = r.get('postmortem')
    if pm:
        flag = {True: 'yes', False: 'no'}
        rows = []
        for v in (pm.get('views') or {}).values():
            scored = v.get('status', 'scored') == 'scored'
            note = DASH if scored else ' '.join(_e(x) for x in (v.get('status'), v.get('text')) if x)
            rows.append([_text(v.get('label')), _text(v.get('forecast')), _num(v.get('forecast_score'), 1, False),
                         _pct(v.get('probability_of_actual')), flag.get(v.get('correct'), DASH),
                         _num(v.get('brier'), 2, False), note or DASH])
        if pm.get('actual') is None:
            status = ' '.join(_e(x) for x in (pm.get('status'), pm.get('text')) if x) or DASH
            out.append(f'<p>Postmortem: {status}</p>')
        else:
            out.append(f'<p>Actual: {_text(pm.get("actual"))} ({_num(pm.get("actual_bps"), 0)} bp), '
                       f'{_text(pm.get("actual_date"))}</p>')
        out.append(_table(['View', 'Forecast', 'Score', 'Prob. of actual', 'Correct', 'Brier', 'Status'], rows,
                          'Scores'))
    return ''.join(out)


# ── event page ───────────────────────────────────────────────────────────────

def _event_page(record: dict, now: datetime) -> str:
    kind, release_at = record['kind'], datetime.fromisoformat(record['release_at'])
    released = now >= release_at
    head = f'<p>{_e(KIND_NAMES.get(kind, kind))} · release {_at(record["release_at"])}</p>'

    prev, rev = record.get('preview'), record.get('review')
    if record.get('backfilled'):
        preview = '<p>Added at launch; no preview.</p>'
    elif prev is None:
        preview = '<p>No pre-release run recorded.</p>' if released else \
                  '<p>Preview builds on each run until the release.</p>'
    else:
        body = _cpi_preview(prev, record) if kind == 'cpi' else _fomc_preview(prev) if kind == 'fomc' else ''
        preview = f'<p class="note">As of {_at(prev.get("as_of") or prev.get("generated_at"))}</p>{body}'

    if rev is None:
        if released:
            review = '<p>Review not recorded yet.</p>'
        elif kind == 'fomc':
            review = '<p>Review after the 2:00 ET decision.</p>'
        else:
            review = f'<p>Review after the {_clock(release_at)} ET release.</p>'
    else:
        body = _cpi_review(rev, record) if kind == 'cpi' else _fomc_review(rev) if kind == 'fomc' else ''
        pending = rev.get('pending') or []
        note = f'<p>Pending: {_e(", ".join(pending))}.</p>' if pending else ''
        unavailable = rev.get('unavailable') or []
        if unavailable:
            note += f'<p>Not available: {_e(", ".join(str(u) for u in unavailable))}.</p>'
        review = f'<p class="note">Updated {_at(rev.get("updated_at"))}</p>{note}{body}'
    return _page(record['title'], f'{head}<h2>Preview</h2>{preview}<h2>Review</h2>{review}')


# ── index and archive ────────────────────────────────────────────────────────

def _link_rows(records) -> str:
    rows = [[f'<a href="{_e(r["event_id"])}.html">{_e(r["title"])}</a>', _e(KIND_NAMES.get(r['kind'], r['kind'])),
             _at(r['release_at'])] for r in records]
    return _table(['Event', 'Kind', 'Release'], rows)


def _index(records: list[dict], now: datetime) -> str:
    today = now.astimezone(ET).date()
    start = today - timedelta(days=today.weekday())
    end = start + timedelta(days=6)
    when = lambda r: datetime.fromisoformat(r['release_at'])  # noqa: E731
    week = sorted((r for r in records if start <= when(r).astimezone(ET).date() <= end), key=when)
    ids = {r['event_id'] for r in week}
    recent = sorted((r for r in records if r.get('review') is not None and r['event_id'] not in ids),
                    key=when, reverse=True)[:10]
    return _page('Release desk', f'<h2>This week</h2>{_link_rows(week) if week else "<p>No events this week.</p>"}'
                                 f'<h2>Recent reviews</h2>{_link_rows(recent) if recent else "<p>None yet.</p>"}')


def _archive(records: list[dict]) -> str:
    out = []
    for kind in sorted({r['kind'] for r in records}):
        out.append(f'<h2>{_e(KIND_NAMES.get(kind, kind))}</h2>')
        mine = sorted((r for r in records if r['kind'] == kind),
                      key=lambda r: datetime.fromisoformat(r['release_at']), reverse=True)
        month = None
        for r in mine:
            m = datetime.fromisoformat(r['release_at']).astimezone(ET).strftime('%B %Y')
            if m != month:
                out.append(f'<h3>{_e(m)}</h3>')
                month = m
            out.append(_link_rows([r]))
    return _page('Archive', ''.join(out))


def render_site(records: list[dict], out_dir: Path, now: datetime) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = {'index.html': _index(records, now), 'archive.html': _archive(records)}
    for r in records:
        pages[f'{r["event_id"]}.html'] = _event_page(r, now)
    paths = []
    for name, html in pages.items():
        (out_dir / name).write_text(html, encoding='utf-8')
        paths.append(out_dir / name)
    shutil.copyfile(STATIC / 'style.css', out_dir / 'style.css')
    paths.append(out_dir / 'style.css')
    return paths
