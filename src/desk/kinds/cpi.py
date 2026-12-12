"""CPI release kind: pure preview and review sections from already-fetched inputs.

Fetching and saving happen in the desk build (Task 8); rendering in the renderer (Task 7).
Everything here is tables and numbers, no prose.

Units: m/m and y/y are percent; ``weight`` in ``item_meta`` is the model item's share of
headline (normalized to sum to 1), so ``weight * m/m`` is pp of headline m/m. Misses are
forecast − actual (positive = the forecast was too high), as in ``forecast_tracker``.

Input shapes
------------
- ``nowcast``: ``desk.cpi_nowcast.release_nowcast`` output
  ``{'reference','headline_yoy','core_yoy','headline_mom','core_mom','items_yoy'}``.
- ``consensus``: ``{'headline_mom','core_mom','headline_yoy','core_yoy'}``, floats or None
  (missing keys count as None; Nasdaq usually has no y/y consensus). Built from the Nasdaq rows
  for release-list entries ``cpi`` (headline m/m) and ``core_cpi`` (core m/m).
- ``actuals``: same keys as ``consensus``; see ``actuals_from_levels``.
- item series: ``{bls_code: SA pd.Series}`` (month-start index) for ``ITEM_BLS_CODE`` values plus
  ``SA0`` and ``SA0L1E``; ``item_context`` turns them into the preview's ``last_month`` input.
- ``hf``: ``hf_inputs`` output.
- ``fed_history``: records of ``data/processed/fed_decision_history.json`` (schema 2).
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yaml

from desk.cpi_detail import unusual_moves
from desk.cpi_nowcast import CORE_LEVEL_ID, HEADLINE_LEVEL_ID, mom_from_yoy
from desk.records import ET

CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'
KIND = 'cpi'
FIELDS = ('headline_mom', 'core_mom', 'headline_yoy', 'core_yoy')
AGG_CODES = {'headline': 'SA0', 'core': 'SA0L1E'}
REVIEW_SECTIONS = ('scoreboard', 'fixed_lines', 'miss_by_category', 'unusual', 'watchlist', 'fed')


# ── configuration ────────────────────────────────────────────────────────────

def _item_configs() -> dict:
    from inflation.models.model_registry import build_item_configs, load_config
    return build_item_configs(load_config())


def _bls_code(fred_id: str) -> str | None:
    if fred_id == 'CPIENGSL':
        return 'SA0E'
    if fred_id.startswith('CUSR0000'):
        return fred_id[8:]
    return None


ITEM_BLS_CODE: dict[str, str] = {k: c for k, cfg in _item_configs().items()
                                 if (c := _bls_code(cfg.fred_id))}


def load_item_meta() -> dict[str, dict]:
    """``{item: {'label', 'group', 'weight'}}`` for the 17 model items, config order, weights summing to 1."""
    configs = _item_configs()
    total = sum(c.weight for c in configs.values())
    return {k: {'label': re.sub(r'\s*\(v\d+\)$', '', c.label), 'group': c.group,
                'weight': c.weight / total} for k, c in configs.items()}


def _load_yaml(name: str, path: Path | None) -> list[dict]:
    return list(yaml.safe_load((path or CONFIG_DIR / name).read_text()) or [])


def load_lines(path: Path | None = None) -> list[dict]:
    """Fixed review lines, ``[{'code', 'label'}]`` in display order."""
    return _load_yaml('cpi_lines.yaml', path)


def load_watchlist(path: Path | None = None) -> list[dict]:
    """Owner-edited watchlist, ``[{'code', 'label'}]``."""
    return _load_yaml('watchlist.yaml', path)


def load_hf_inputs(path: Path | None = None) -> list[dict]:
    """High-frequency check rows ``[{'item', 'input', 'label', 'source', 'column'}]``."""
    return _load_yaml('cpi_hf_inputs.yaml', path)


# ── events ───────────────────────────────────────────────────────────────────

def event_id(reference: str) -> str:
    return f'cpi-{reference}'


def title(reference: str) -> str:
    return f"CPI · {pd.Period(reference, 'M').strftime('%B %Y')}"


def events(cpi_events: dict[str, str], today: date, window_days: int = 7) -> list[tuple[str, datetime]]:
    """References whose release (ET date) is within ``window_days`` of ``today``, by release time.

    ``cpi_events`` is ``inflation.data.release_calendar.load_state()['sources']['cpi']['events']``.
    """
    out = []
    for ref, iso in cpi_events.items():
        at = datetime.fromisoformat(iso)
        if abs((at.astimezone(ET).date() - today).days) <= window_days:
            out.append((ref, at))
    return sorted(out, key=lambda e: e[1])


# ── helpers ──────────────────────────────────────────────────────────────────

def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _by_period(series) -> pd.Series:
    s = pd.Series(series).dropna()
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).to_period('M')
    return s[~s.index.duplicated(keep='last')]


def _at(s: pd.Series, p: pd.Period):
    return _num(s.get(p))


def _pct(a, b):
    return (a / b - 1) * 100 if a is not None and b else None


def _sub(a, b):
    return a - b if a is not None and b is not None else None


def _sign(x):
    return None if x is None or x == 0 else x > 0


def _when(iso: str) -> datetime:
    at = datetime.fromisoformat(iso)
    return at if at.tzinfo else at.replace(tzinfo=ET)


# ── preview ──────────────────────────────────────────────────────────────────

def item_context(item_series: dict[str, pd.Series], reference: str,
                 item_codes: dict[str, str] | None = None) -> dict[str, dict]:
    """The preview's ``last_month`` input, from released SA index levels.

    Returns ``{key: {'last_mom', 'last_yoy', 'avg3_mom', 'level_t1', 'level_t12'}}`` for each model
    item with a BLS code in ``item_series`` plus ``'headline'`` (SA0) and ``'core'`` (SA0L1E).
    ``last_mom`` is the m/m of the month before ``reference`` (the latest released); ``avg3_mom``
    the mean m/m of the three months before ``reference`` (None if any is missing, e.g. across
    BLS's missing 2025-10).
    """
    codes = dict(item_codes if item_codes is not None else ITEM_BLS_CODE) | AGG_CODES
    p = pd.Period(reference, 'M')
    out = {}
    for key, code in codes.items():
        if code not in item_series:
            continue
        s = _by_period(item_series[code])
        moms = [_pct(_at(s, p - k), _at(s, p - k - 1)) for k in (1, 2, 3)]
        out[key] = {'last_mom': moms[0], 'last_yoy': _pct(_at(s, p - 1), _at(s, p - 13)),
                    'avg3_mom': sum(moms) / 3 if None not in moms else None,
                    'level_t1': _at(s, p - 1), 'level_t12': _at(s, p - 12)}
    return out


def _item_mom(yoy, ctx: dict | None):
    yoy = _num(yoy)
    if yoy is None or not ctx or not ctx.get('level_t1') or ctx.get('level_t12') is None:
        return None
    return mom_from_yoy(yoy, ctx['level_t12'], ctx['level_t1'])


def hf_inputs(rows: list[dict], daily: pd.DataFrame | None, monthly: pd.DataFrame | None,
              reference: str) -> list[dict]:
    """Input moves over the reference month: config rows plus ``input_change_pct`` and ``unit``.

    ``daily``: ``inflation_daily_hf.parquet`` frame (DatetimeIndex); change = % change of the
    reference-month mean over the prior month's mean. ``monthly``: ``inflation_monthly.csv`` frame
    indexed by month-start date; change = value at the reference month minus the prior month (pp).
    A missing frame, column or month gives None.
    """
    p = pd.Period(reference, 'M')
    out = []
    for row in rows:
        frame = daily if row['source'] == 'daily_hf' else monthly
        col = row.get('column', row['input'])
        change = None
        if frame is not None and col in frame.columns:
            s = frame[col].dropna()
            months = pd.DatetimeIndex(pd.to_datetime(s.index)).to_period('M')
            means = s.groupby(months).mean()
            cur, prev = _at(means, p), _at(means, p - 1)
            change = _pct(cur, prev) if row['source'] == 'daily_hf' else _sub(cur, prev)
        out.append({'item': row['item'], 'input': row['input'], 'label': row['label'],
                    'source': row['source'], 'input_change_pct': change,
                    'unit': '%' if row['source'] == 'daily_hf' else 'pp'})
    return out


def build_preview(reference: str, nowcast: dict, item_meta: dict, last_month: dict,
                  consensus: dict, hf: list[dict], history: list[dict]) -> dict:
    """Preview sections for ``reference`` (pass to ``records.merge_preview``).

    - ``scoreboard``: ``{headline|core: {mom|yoy: {'ours', 'consensus', 'last'}}}`` (``last`` = the
      previous month's released value from SA0/SA0L1E).
    - ``drivers``: per model item (``item_meta`` order) ``{'item', 'label', 'group', 'weight',
      'ours_yoy', 'ours_mom', 'last_mom', 'contrib_change_pp'}``; ``ours_mom`` from the item's SA
      BLS index via ``mom_from_yoy`` (None for residual items), ``contrib_change_pp`` =
      weight × (ours_mom − last_mom), pp of headline m/m.
    - ``hf_check``: per ``hf`` row ``{'item', 'input', 'label', 'source', 'unit', 'input_change_pct',
      'item_ours_mom', 'item_3m_avg_mom', 'agrees'}``; ``agrees`` = sign(input change) ==
      sign(ours − 3m avg), None when either is missing or zero.
    - ``path``: ``{'first', 'final', 'points'}``; points are ``history`` entries (``as_of`` plus
      headline/core m/m and y/y, and ``source`` if given) then this run (``as_of`` None).
    - ``snapshot``: ``{headline_mom, core_mom, headline_yoy, core_yoy, items_yoy}``.
    """
    consensus = consensus or {}
    nowcast = nowcast or {}
    last_month = last_month or {}
    items_yoy = {k: _num(v) for k, v in (nowcast.get('items_yoy') or {}).items()}
    scoreboard = {}
    for agg in ('headline', 'core'):
        ctx = last_month.get(agg) or {}
        scoreboard[agg] = {m: {'ours': _num(nowcast.get(f'{agg}_{m}')),
                               'consensus': _num(consensus.get(f'{agg}_{m}')),
                               'last': ctx.get(f'last_{m}')} for m in ('mom', 'yoy')}
    drivers = []
    for key, meta in item_meta.items():
        ctx = last_month.get(key)
        ours = _item_mom(items_yoy.get(key), ctx)
        last = (ctx or {}).get('last_mom')
        change = _sub(ours, last)
        drivers.append({'item': key, 'label': meta['label'], 'group': meta['group'],
                        'weight': meta['weight'], 'ours_yoy': _num(items_yoy.get(key)),
                        'ours_mom': ours, 'last_mom': last,
                        'contrib_change_pp': meta['weight'] * change if change is not None else None})
    by_item = {d['item']: d for d in drivers}
    hf_check = []
    for row in hf:
        ours = (by_item.get(row['item']) or {}).get('ours_mom')
        avg3 = (last_month.get(row['item']) or {}).get('avg3_mom')
        a, b = _sign(_num(row.get('input_change_pct'))), _sign(_sub(ours, avg3))
        hf_check.append({'item': row['item'], 'input': row['input'], 'label': row['label'],
                         'source': row.get('source'), 'unit': row.get('unit'),
                         'input_change_pct': _num(row.get('input_change_pct')),
                         'item_ours_mom': ours, 'item_3m_avg_mom': avg3,
                         'agrees': None if a is None or b is None else a == b})
    snapshot = {f: _num(nowcast.get(f)) for f in FIELDS} | {'items_yoy': items_yoy}
    points = [{'as_of': h.get('as_of'), **{f: h.get(f) for f in FIELDS},
               **({'source': h['source']} if 'source' in h else {})} for h in history]
    points.append({'as_of': None, **{f: snapshot[f] for f in FIELDS}})
    return {'reference': reference, 'scoreboard': scoreboard, 'drivers': drivers,
            'hf_check': hf_check, 'path': {'first': points[0], 'final': points[-1], 'points': points},
            'snapshot': snapshot}


# ── review ───────────────────────────────────────────────────────────────────

def actuals_from_levels(levels: dict[str, dict[str, float]], reference: str,
                        fallback: dict | None = None) -> dict:
    """Released headline/core m/m and y/y from SA index levels, else ``fallback`` (Nasdaq actual).

    ``levels`` is the official-values dict ``{'CPIAUCSL'|'CPILFESL': {'YYYY-MM-01': level}}``.
    """
    p = pd.Period(reference, 'M')
    fallback = fallback or {}
    out = {}
    for agg, sid in (('headline', HEADLINE_LEVEL_ID), ('core', CORE_LEVEL_ID)):
        raw = (levels or {}).get(sid) or {}
        lv = {pd.Period(k[:7], 'M'): _num(v) for k, v in raw.items()}
        cur = lv.get(p)
        for m, back in (('mom', 1), ('yoy', 12)):
            value = _pct(cur, lv.get(p - back))
            out[f'{agg}_{m}'] = value if value is not None else _num(fallback.get(f'{agg}_{m}'))
    return out


def _line_rows(cfg: list[dict], detail: dict) -> list[dict]:
    rows = []
    for ln in cfg:
        d = detail.get(ln['code']) or {}
        rows.append({'code': ln['code'], 'label': ln['label'],
                     **{k: d.get(k) for k in ('mom', 'yoy', 'm3_ann', 'weight', 'contrib_bp')},
                     'sa': d.get('sa')})
    return rows


def _market_as_of(rec: dict):
    return ((rec.get('views') or {}).get('market') or {}).get('market_as_of') or rec.get('market_as_of')


def _view(rec: dict, name: str):
    v = (rec.get('views') or {}).get(name) or {}
    return v if v.get('available', True) and v.get('probabilities') else None


def _cpi_period(rec: dict):
    period = (((_view(rec, 'observed') or {}).get('provenance') or {}).get('cpi') or {}).get('period')
    return str(period)[:7] if period else None


def _market_entry(rec):
    v = _view(rec, 'market')
    return {'generated_at': rec.get('generated_at'), 'meeting_date': rec.get('meeting_date'),
            'market_as_of': _market_as_of(rec), 'probabilities': v['probabilities'],
            'expected_bps': v.get('expected_bps'), 'call': v.get('call')}


def _model_entry(rec):
    v = _view(rec, 'observed')
    return {'generated_at': rec.get('generated_at'), 'meeting_date': rec.get('meeting_date'),
            'cpi_period': _cpi_period(rec), 'probabilities': v['probabilities'], 'call': v.get('call')}


def fed_implications(fed_history: list[dict], reference: str, release_at: datetime) -> dict:
    """Next-meeting market and observed-model odds before vs after the print.

    Market: ``before`` = last record whose settlement (``views.market.market_as_of``) is dated
    before the release's ET date; ``after`` = first record settled on or after it. Model (observed
    view): ``before`` = last record generated before ``release_at``; ``after`` = first record whose
    observed provenance ``cpi.period`` is the reference month. ``after`` is picked first; once it
    exists, ``before`` must be about the same ``meeting_date`` (a CPI print the day after an FOMC
    decision would otherwise compare two meetings) and is None when no such record exists. Each
    entry names its ``meeting_date``; a missing entry is None.
    """
    release_day = release_at.astimezone(ET).date().isoformat()
    recs = sorted((r for r in fed_history or [] if r.get('generated_at')),
                  key=lambda r: _when(r['generated_at']))
    market = sorted((r for r in recs if _view(r, 'market') and _market_as_of(r)),
                    key=lambda r: (_market_as_of(r), _when(r['generated_at'])))
    model = [r for r in recs if _view(r, 'observed')]
    after = next((r for r in market if _market_as_of(r) >= release_day), None)
    m_after = next((r for r in model if _cpi_period(r) == reference), None)

    def same_meeting(rows, ref):
        return [r for r in rows if ref is None or r.get('meeting_date') == ref.get('meeting_date')]

    before = same_meeting([r for r in market if _market_as_of(r) < release_day], after)
    m_before = same_meeting([r for r in model if _when(r['generated_at']) < release_at], m_after)
    return {'market_before': _market_entry(before[-1]) if before else None,
            'market_after': _market_entry(after) if after else None,
            'model_before': _model_entry(m_before[-1]) if m_before else None,
            'model_after': _model_entry(m_after) if m_after else None}


def build_review(reference: str, record: dict, detail: dict | None, history: tuple[dict, dict] | None,
                 consensus: dict, actuals: dict, fed_history: list[dict], release_at: datetime,
                 lines_cfg: list[dict], watch_cfg: list[dict], *, item_meta: dict | None = None,
                 item_codes: dict[str, str] | None = None) -> dict:
    """Review sections for ``reference`` (pass to ``records.merge_review``).

    ``detail`` is ``cpi_detail.build_detail`` for the reference month and ``history`` the
    ``(history_sa, history_nsa)`` series dicts for ``unusual_moves``; both None when BLS is
    unavailable. "Ours" comes only from the frozen ``record['preview']['snapshot']``.

    - ``scoreboard``: ``{headline|core: {mom|yoy: {'actual', 'ours', 'consensus', 'miss_ours',
      'miss_consensus'}}}``, miss = forecast − actual. Consensus falls back to the frozen
      preview's when ``consensus`` lacks a value.
    - ``fixed_lines`` / ``watchlist``: per config line ``{'code', 'label', 'mom', 'yoy', 'm3_ann',
      'weight', 'contrib_bp', 'sa'}`` (values None when BLS lacks the line; ``sa`` False = NSA).
    - ``miss_by_category``: per item with a BLS line ``{'item', 'label', 'group', 'weight',
      'ours_yoy', 'actual_yoy', 'miss_pp'}`` with miss_pp = (ours_yoy − actual_yoy) × weight (pp of
      headline), sorted by |miss_pp| (None last). None without a frozen preview (never filled).
    - ``unusual``: ``cpi_detail.unusual_moves`` output, excluding fixed-line and watchlist codes.
    - ``fed``: ``fed_implications`` output.
    - ``pending``: section names still missing data that a later run can fill.
    """
    item_meta = item_meta if item_meta is not None else load_item_meta()
    codes = item_codes if item_codes is not None else ITEM_BLS_CODE
    preview = (record or {}).get('preview')
    snap = (preview or {}).get('snapshot') or {}
    frozen_cons = (preview or {}).get('scoreboard') or {}
    consensus = consensus or {}
    actuals = actuals or {}
    pending = []

    scoreboard = {}
    for agg in ('headline', 'core'):
        scoreboard[agg] = {}
        for m in ('mom', 'yoy'):
            actual, ours = _num(actuals.get(f'{agg}_{m}')), _num(snap.get(f'{agg}_{m}'))
            cons = _num(consensus.get(f'{agg}_{m}'))
            if cons is None:
                cons = _num(((frozen_cons.get(agg) or {}).get(m) or {}).get('consensus'))
            scoreboard[agg][m] = {'actual': actual, 'ours': ours, 'consensus': cons,
                                  'miss_ours': _sub(ours, actual), 'miss_consensus': _sub(cons, actual)}
    if any(scoreboard[a][m]['actual'] is None for a in scoreboard for m in ('mom', 'yoy')):
        pending.append('scoreboard')

    fixed = watch = unusual = misses = None
    if detail is not None:
        fixed = _line_rows(lines_cfg, detail)
        watch = _line_rows(watch_cfg, detail)
        if history is not None:
            exclude = {ln['code'] for ln in list(lines_cfg) + list(watch_cfg)}
            unusual = unusual_moves(detail, history[0], history[1], reference, exclude)
    if preview is not None and detail is not None:
        items_yoy = snap.get('items_yoy') or {}
        misses = []
        for key, meta in item_meta.items():
            code = codes.get(key)
            if code is None:
                continue
            ours, actual = _num(items_yoy.get(key)), _num((detail.get(code) or {}).get('yoy'))
            miss = _sub(ours, actual)
            misses.append({'item': key, 'label': meta['label'], 'group': meta['group'],
                           'weight': meta['weight'], 'ours_yoy': ours, 'actual_yoy': actual,
                           'miss_pp': miss * meta['weight'] if miss is not None else None})
        misses.sort(key=lambda r: (r['miss_pp'] is None, -abs(r['miss_pp'] or 0)))
    if fixed is None:
        pending.append('fixed_lines')
    if misses is None and preview is not None:
        pending.append('miss_by_category')
    if unusual is None:
        pending.append('unusual')
    if watch is None:
        pending.append('watchlist')

    fed = fed_implications(fed_history, reference, release_at)
    if fed['market_after'] is None or fed['model_after'] is None:
        pending.append('fed')

    return {'reference': reference, 'scoreboard': scoreboard, 'fixed_lines': fixed,
            'miss_by_category': misses, 'unusual': unusual, 'watchlist': watch, 'fed': fed,
            'pending': [s for s in REVIEW_SECTIONS if s in pending]}
