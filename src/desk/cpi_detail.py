"""CPI line metrics and unusual-move scoring (pure computation on pandas Series).

Units: ``mom``/``yoy``/``m3_ann`` are percent; ``weight`` is the relative importance in percent
of all items, so ``contrib_bp = weight * mom`` is basis points of headline m/m.  "bp of core" is
``weight / core_weight * mom * 100``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from desk.bls import is_core

MIN_OBS = 14
WINDOW = 60
MIN_USABLE = 36
Z_CORE = 3.0
Z_OUTSIDE = 4.0
OUTSIDE_FLOOR_BP = 2.0
MAX_CORE = 10
MAX_OUTSIDE = 5
MAX_CONTRIB = 5
FLIP_RUN = 6
COVID = (pd.Period('2020-04', 'M'), pd.Period('2020-12', 'M'))
AGGREGATES = {'SA0', 'SA0L1E'}
CORE_ROOT = 'SA0L1E'


def _grid(series: pd.Series, month: str) -> pd.Series:
    """Series through ``month`` on a complete monthly PeriodIndex (gaps are NaN)."""
    s = series.dropna()
    s.index = pd.DatetimeIndex(s.index).to_period('M')
    s = s[~s.index.duplicated(keep='last')].sort_index()
    s = s[s.index <= pd.Period(month, 'M')]
    if s.empty:
        return s
    return s.reindex(pd.period_range(s.index[0], s.index[-1], freq='M'))


def _mom(g: pd.Series) -> pd.Series:
    return (g / g.shift(1) - 1) * 100


def _yoy(g: pd.Series) -> pd.Series:
    return (g / g.shift(12) - 1) * 100


def _val(s: pd.Series, p: pd.Period):
    v = s.get(p)
    return None if v is None or pd.isna(v) else float(v)


def line_metrics(series: pd.Series, month: str, weight: float | None, sa: bool) -> dict | None:
    g = _grid(series, month)
    p = pd.Period(month, 'M')
    if int(g.notna().sum()) < MIN_OBS or _val(g, p) is None:
        return None
    mom_s = _mom(g)
    mom = _val(mom_s, p)
    m3 = None
    if sa and _val(g, p - 3) is not None:
        m3 = ((g[p] / g[p - 3]) ** 4 - 1) * 100
    return {'mom': mom, 'yoy': _val(_yoy(g), p), 'm3_ann': m3, 'prev_mom': _val(mom_s, p - 1),
            'contrib_bp': weight * mom if weight is not None and mom is not None else None,
            'sa': bool(sa)}


def build_detail(sa: dict[str, pd.Series], nsa: dict[str, pd.Series], catalog: list[dict],
                 month: str) -> dict[str, dict]:
    out = {}
    for ln in catalog:
        code = ln['code']
        m = None
        if code in sa:
            m = line_metrics(sa[code], month, ln.get('weight'), True)
        if m is None and code in nsa:
            m = line_metrics(nsa[code], month, ln.get('weight'), False)
        if m is None:
            continue
        out[code] = {**m, 'name': ln['name'], 'weight': ln.get('weight'), 'parent': ln.get('parent'),
                     'ancestors': list(ln.get('ancestors', [])), 'is_leaf': ln.get('is_leaf'),
                     'core': is_core(ln)}
    return out


def _quantity(series: pd.Series, month: str, sa: bool) -> pd.Series:
    """Series scored for unusualness: m/m (SA) or the monthly change in y/y, in pp (NSA)."""
    g = _grid(series, month)
    return _mom(g) if sa else _yoy(g).diff()


def _score(q: pd.Series, month: str):
    p = pd.Period(month, 'M')
    cur = _val(q, p)
    if cur is None:
        return None, None
    win = q[[i for i in q.index if p - WINDOW <= i < p and not COVID[0] <= i <= COVID[1]]].dropna()
    if len(win) < MIN_USABLE:
        return None, None
    med = float(np.median(win))
    mad = float(np.median(np.abs(win - med)))
    if mad < 1e-12:
        return None, None
    return (cur - med) / (1.4826 * mad), med


def _note(q: pd.Series, month: str, med: float) -> str:
    p = pd.Period(month, 'M')
    cur = _val(q, p)
    if cur is None or cur == med:
        return ''
    earlier = q[q.index < p].dropna()
    sign_up = cur > 0
    # calendar-consecutive run of opposite-sign months immediately before (zero ends it)
    run, k = 0, p - 1
    while cur != 0:
        v = _val(earlier, k)
        if v is None or v == 0 or (v > 0) == sign_up:
            break
        run += 1
        k -= 1
    if run >= FLIP_RUN:
        return f"first {'rise' if sign_up else 'decline'} in {run} months"
    up = cur > med  # direction of the surprise, not the sign of the move
    if up:
        phrase = 'largest rise' if cur > 0 else 'smallest decline' if cur < 0 else 'highest'
        hit = earlier[earlier >= cur]
    else:
        phrase = 'largest decline' if cur < 0 else 'smallest rise' if cur > 0 else 'lowest'
        hit = earlier[earlier <= cur]
    return f'{phrase} since {hit.index[-1]}' if len(hit) else f'{phrase} on record'


def _entry(code, d, z, note, core_bp):
    return {'code': code, 'name': d['name'], 'mom': d['mom'], 'yoy': d['yoy'], 'z': z,
            'contrib_core_bp': core_bp, 'contrib_bp': d['contrib_bp'], 'note': note,
            'parent_name': None, 'sa': d['sa']}


def _dedupe(entries: list[dict], detail: dict) -> list[dict]:
    """Drop a line when one of its descendants is also listed; the child names the dropped parent."""
    listed = {e['code'] for e in entries}
    out = []
    for e in entries:
        if any(e['code'] in detail[o]['ancestors'] for o in listed if o != e['code']):
            continue
        anc = detail[e['code']]['ancestors']  # nearest first
        near = next((a for a in anc if a in listed), None)
        if near:
            e['parent_name'] = detail[near]['name']
        out.append(e)
    return out


def unusual_moves(detail: dict, history_sa: dict, history_nsa: dict, month: str,
                  exclude: set[str]) -> dict:
    skip = set(exclude) | AGGREGATES
    cw = (detail.get(CORE_ROOT) or {}).get('weight')
    cache: dict[str, tuple] = {}

    def scored(code):
        if code not in cache:
            d = detail[code]
            hist = (history_sa if d['sa'] else history_nsa).get(code)
            if hist is None:
                cache[code] = (None, None, None)
            else:
                q = _quantity(hist, month, d['sa'])
                z, med = _score(q, month)
                cache[code] = (z, q, med)
        return cache[code]

    def core_bp(d, mom):
        if cw and d['weight'] is not None and mom is not None:
            return d['weight'] / cw * mom * 100
        return None

    def note(code):
        z, q, med = scored(code)
        return _note(q, month, med) if z is not None else ''

    # only leaf lines (SE*/SS*) are candidates; aggregates would double count across levels
    pool = {c: d for c, d in detail.items() if c not in skip and d['is_leaf']}
    core, outside = [], []
    for code, d in pool.items():
        z = scored(code)[0]
        if z is None:
            continue
        if d['core'] and abs(z) >= Z_CORE:
            core.append(_entry(code, d, z, note(code), core_bp(d, d['mom'])))
        elif not d['core'] and abs(z) >= Z_OUTSIDE and d['contrib_bp'] is not None \
                and abs(d['contrib_bp']) >= OUTSIDE_FLOOR_BP:
            outside.append(_entry(code, d, z, note(code), None))
    core.sort(key=lambda e: -abs(e['z']))
    outside.sort(key=lambda e: -abs(e['z']))

    contrib, change = [], []
    for code, d in pool.items():
        if not d['core']:
            continue
        bp = core_bp(d, d['mom'])
        if bp is None:
            continue
        e = _entry(code, d, scored(code)[0], note(code), bp)
        contrib.append((abs(bp), e))
        pbp = core_bp(d, d['prev_mom'])
        if pbp is not None:
            change.append((abs(bp - pbp), dict(e, change_bp=bp - pbp)))
    top = lambda rows: [e for _, e in sorted(rows, key=lambda r: -r[0])]  # noqa: E731
    return {'core': _dedupe(core, detail)[:MAX_CORE],
            'outside_core': _dedupe(outside, detail)[:MAX_OUTSIDE],
            'core_contributors': _dedupe(top(contrib), detail)[:MAX_CONTRIB],
            'core_change_contributors': _dedupe(top(change), detail)[:MAX_CONTRIB]}
