"""BLS client for the release desk: CPI time series, item catalog, relative-importance weights.

Ported from the private macro repo's bls_api.py / cpi_dashboard.py. Network access goes
through injectable getters so tests never touch the network:

- series getter:  ``get(url, payload: dict) -> dict``  (POST JSON, returns decoded JSON)
- text getter:    ``get(url) -> str``                   (GET, returns body text)

Both default to urllib with the User-Agent from ``inflation.data.release_calendar``.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from datetime import timedelta
from html import unescape
from pathlib import Path

import pandas as pd

from inflation.data.release_calendar import user_agent
from shared.paths import DATA_PROC

API_URL = 'https://api.bls.gov/publicAPI/v2/timeseries/data/'
CATALOG_URL = 'https://download.bls.gov/pub/time.series/cu/cu.item'
RI_URL = 'https://www.bls.gov/cpi/tables/relative-importance/{year}.htm'
CHUNK = 50            # series per request with a registration key
CHUNK_ANON = 25       # without one: BLS truncates a longer list and still reports success
MAX_YEARS = 20
SERIES_TTL = 6 * 3600
CATALOG_TTL = 90 * 86400
CACHE_DIR = DATA_PROC / 'bls_cpi'

NON_CORE_ROOTS = {'SAF', 'SAF1', 'SA0E', 'SACE', 'SEHF', 'SETB', 'SEHE'}
NON_CORE_PREFIXES = ('SEF', 'SEHE', 'SEHF', 'SETB')


class BLSError(RuntimeError):
    pass


def default_user_agent() -> str:
    return user_agent('cpi')


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', 'User-Agent': default_user_agent()})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except Exception as e:
        raise BLSError(f'BLS request failed: {type(e).__name__}: {e}') from e


def _get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={'User-Agent': default_user_agent()})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode('utf-8', errors='replace')
    except Exception as e:
        raise BLSError(f'BLS fetch failed: {url}: {type(e).__name__}: {e}') from e


def _fresh(path: Path, ttl: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < ttl


def _parse_series(obj: dict) -> pd.Series:
    rows = {}
    for d in obj.get('data', []):
        period = str(d.get('period', ''))
        if not period.startswith('M') or period == 'M13':
            continue
        try:
            rows[pd.Timestamp(year=int(d['year']), month=int(period[1:]), day=1)] = float(d['value'])
        except (ValueError, TypeError, KeyError):
            continue
    return pd.Series(rows, dtype=float).sort_index()


def _windows(start: int, end: int) -> list[tuple[int, int]]:
    out, y = [], start
    while y <= end:
        out.append((y, min(y + MAX_YEARS - 1, end)))
        y += MAX_YEARS
    return out


def _key_rejected(res: dict) -> bool:
    return res.get('status') != 'REQUEST_SUCCEEDED' and any(
        'key' in str(m).lower() and ('invalid' in str(m).lower() or 'expired' in str(m).lower())
        for m in res.get('message', []))


def _checked(res: dict, chunk: list[str]) -> list[dict]:
    """The response's series, or BLSError unless BLS answered every id in ``chunk`` in full.

    BLS reports success while silently truncating (series list or year range "reduced to the
    system-allowed limit") or throttling ("threshold"); both are errors. Each requested id must
    come back, unless a message names it as not found ("does not exist" / "No Data Available").
    """
    msgs = [str(m) for m in res.get('message') or []]
    if res.get('status') != 'REQUEST_SUCCEEDED':
        raise BLSError(f"BLS status {res.get('status')}: {'; '.join(msgs[:3])}")
    limited = [m for m in msgs if 'reduced to the system-allowed limit' in m.lower() or 'threshold' in m.lower()]
    if limited:
        raise BLSError(f'BLS limited the request: {limited[0]}')
    series = (res.get('Results') or {}).get('series') or []
    returned = {s.get('seriesID') for s in series}
    not_found = {tok for m in msgs if 'does not exist' in m.lower() or 'no data available' in m.lower()
                 for tok in re.findall(r'[A-Za-z0-9]+', m)}
    missing = [sid for sid in chunk if sid not in returned and sid not in not_found]
    if missing:
        raise BLSError(f'BLS returned {len(chunk) - len(missing)} of {len(chunk)} requested series')
    return series


def fetch_series(ids: list[str], *, start_year: int, end_year: int, get=None,
                 cache_dir: Path = CACHE_DIR,
                 max_age: timedelta = timedelta(hours=SERIES_TTL // 3600)) -> dict[str, pd.Series]:
    """Monthly series by id (month-start index, M13 dropped).

    ``get(url, payload) -> dict``. Per-series, per-window cache used only while younger than ``max_age``
    (default 6h; ``timedelta(0)`` always refetches). Requests carry ``CHUNK`` ids with a
    ``BLS_API_KEY``, ``CHUNK_ANON`` without; a rejected key is dropped and its chunk re-split and
    retried unauthenticated. Series BLS reports as not found, or returns empty, are dropped.
    Raises BLSError on a non-succeeded status, a truncation or threshold message, or any requested
    id missing from the response without a not-found message (see ``_checked``).
    """
    get = get or _post_json
    cache_dir = Path(cache_dir)
    key = os.environ.get('BLS_API_KEY', '').strip()
    objs: dict[str, list[dict]] = {}
    for lo, hi in _windows(start_year, end_year):
        todo = []
        for sid in ids:
            p = cache_dir / f'{sid}_{lo}_{hi}.json'
            if _fresh(p, max_age.total_seconds()):
                try:
                    objs.setdefault(sid, []).append(json.loads(p.read_text()))
                    continue
                except (ValueError, OSError):
                    pass
            todo.append(sid)
        while todo:
            size = CHUNK if key else CHUNK_ANON
            chunk, todo = todo[:size], todo[size:]
            payload = {'seriesid': chunk, 'startyear': str(lo), 'endyear': str(hi)}
            if key:
                payload['registrationkey'] = key
            res = get(API_URL, payload)
            if key and _key_rejected(res):
                key = ''                       # re-split at the unauthenticated limit
                todo = chunk + todo
                continue
            for s in _checked(res, chunk):
                if not s.get('data'):
                    continue
                objs.setdefault(s['seriesID'], []).append(s)
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{s['seriesID']}_{lo}_{hi}.json").write_text(json.dumps(s))
    out = {}
    for sid in ids:
        parts = [_parse_series(o) for o in objs.get(sid, [])]
        parts = [p for p in parts if not p.empty]
        if parts:
            ser = pd.concat(parts)
            out[sid] = ser[~ser.index.duplicated(keep='last')].sort_index()
    return out


# ── Catalog (cu.item) ────────────────────────────────────────────────────────

def _cached_text(path: Path, url: str, get, ttl: float, valid=bool) -> str:
    """Cached GET; the body is cached only if ``valid(text)`` is truthy, else BLSError."""
    if _fresh(path, ttl):
        cached = path.read_text()
        if valid(cached):
            return cached
    text = get(url)
    if not valid(text):
        raise BLSError(f'unusable response from {url}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def _parse_catalog(text: str) -> list[dict]:
    lines = text.splitlines()
    header = lines[0].strip().split('\t')
    items = []
    for line in lines[1:]:
        parts = line.split('\t')
        if len(parts) < len(header):
            continue
        row = dict(zip(header, parts))
        items.append({'code': row['item_code'].strip(), 'name': row['item_name'].strip(),
                      'display_level': int(row['display_level']),
                      'selectable': row['selectable'].strip().upper() == 'T',
                      'sort_sequence': int(row['sort_sequence'])})
    items.sort(key=lambda x: x['sort_sequence'])
    return items


def _safe_parse_catalog(text: str) -> list[dict]:
    try:
        return _parse_catalog(text)
    except (ValueError, KeyError, IndexError):
        return []


def infer_parents(items: list[dict]) -> dict[str, str | None]:
    """Walk the catalog in sort order; the nearest preceding item with a lower level is the parent."""
    parents, stack = {}, []
    for item in items:
        while stack and stack[-1]['display_level'] >= item['display_level']:
            stack.pop()
        parents[item['code']] = stack[-1]['code'] if stack else None
        stack.append(item)
    return parents


def _norm(name: str) -> str:
    s = name.lower().replace(',', '').replace('.', '').replace("'", '')
    s = s.replace(' and ', ' ').replace('&', '')
    return re.sub(r'\s+', ' ', s).strip()


def _parse_ri_html(html_text: str) -> dict[str, float]:
    weights = {}
    for r in re.findall(r'<tr[^>]*>(.*?)</tr>', html_text, re.DOTALL):
        cells = re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r, re.DOTALL)
        cells = [c for c in (unescape(re.sub(r'<[^>]+>', '', c)).strip() for c in cells) if c]
        if len(cells) < 2:
            continue
        try:
            w = float(cells[1].replace(',', ''))
        except ValueError:
            continue
        if 0 <= w <= 100:
            weights[_norm(cells[0])] = w
    return weights


def load_weights(year: int, *, get=None, cache_dir: Path = CACHE_DIR) -> dict[str, float]:
    """CPI-U relative importance by normalized item name; tries ``year`` then ``year-1``.

    ``get(url) -> str``. Raises BLSError when neither page yields weights.
    """
    get = get or _get_text
    cache_dir = Path(cache_dir)
    last = None
    for y in (year, year - 1):
        try:
            text = _cached_text(cache_dir / f'ri_{y}.html', RI_URL.format(year=y), get, CATALOG_TTL,
                                valid=lambda t: bool(_parse_ri_html(t)))
            return _parse_ri_html(text)
        except BLSError as e:
            last = e
    raise BLSError(f'relative-importance table unavailable: {last}')


def load_catalog(*, get=None, cache_dir: Path = CACHE_DIR, year: int | None = None) -> list[dict]:
    """Selectable CPI items with parent, ancestors, leaf flag and RI weight (None if unmatched).

    ``get(url) -> str`` serves both the cu.item file and the weights page. 90-day cache.
    ``year`` is the weights year to try first (default: current year). If the weights page is
    unavailable the catalog is still returned with ``weight=None`` on every line.
    """
    get = get or _get_text
    cache_dir = Path(cache_dir)
    raw = _parse_catalog(_cached_text(cache_dir / 'cu_item.tsv', CATALOG_URL, get, CATALOG_TTL,
                                      valid=lambda t: bool(_safe_parse_catalog(t))))
    parents = infer_parents(raw)
    try:
        weights = load_weights(year or pd.Timestamp.now().year, get=get, cache_dir=cache_dir)
    except BLSError:
        weights = {}  # degrade: catalog without weights
    items = []
    for i in raw:
        c = i['code']
        if not i['selectable'] or c.startswith('AA') or c.endswith('R'):
            continue
        chain, cur = [], parents.get(c)
        while cur:
            chain.append(cur)
            cur = parents.get(cur)
        items.append({'code': c, 'name': i['name'], 'display_level': i['display_level'],
                      'parent': parents[c], 'ancestors': chain,
                      'is_leaf': c.startswith(('SE', 'SS')), 'weight': weights.get(_norm(i['name']))})
    return items


def is_core(line: dict) -> bool:
    """True when the item is outside food and energy (by code prefix, own code and ancestors)."""
    code = line['code']
    return (not code.startswith(NON_CORE_PREFIXES) and code not in NON_CORE_ROOTS
            and NON_CORE_ROOTS.isdisjoint(line.get('ancestors', [])))
