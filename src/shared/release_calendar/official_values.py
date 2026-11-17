"""Last and Actual for "This week's releases" from official data on FRED.

Nasdaq's feed is unofficial and has gaps (2026-11-16: no listings for Tue-Fri), so a release
whose headline is a FRED series takes its Last and Actual from FRED; Nasdaq stays the only
source of consensus. The series is named per entry in ``weekly_releases.yaml`` as
``fred: {id, calc, unit, digits, scale}``:

- ``pct``: percent change on the prior observation (default unit ``%``, 1 digit);
- ``change``: difference from the prior observation, times ``scale``;
- ``level``: the observation times ``scale``.

Only releases that add a new observation are mapped (not GDP's second and third estimates,
which revise one already out). Actual is the reference period's value, shown only from the
release time on; Last is the period just before it, and is blank when FRED skips a period
(a delayed release never passes an older month off as Last). Values are FRED's latest
vintage, so Last shows the revised prior figure, as Nasdaq does.
"""
from datetime import date, timedelta
import json
import os
import re
from pathlib import Path

import pandas as pd
import requests

from inflation.data.release_calendar import _write
from shared.paths import DATA_PROC, ROOT

URL = 'https://api.stlouisfed.org/fred/series/observations'
CACHE_PATH = DATA_PROC/'weekly_releases_fred.json'
LOOKBACK_DAYS = 800
CALCS = ('pct', 'change', 'level')


def observation_date(reference) -> str | None:
    """FRED observation date for a calendar reference: '2026-10', '2026Q4' or '2026-Q4', or a
    claims week-ending date '2026-11-07'. None for anything else."""
    text = str(reference or '').upper()
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', text): return text
    if re.fullmatch(r'\d{4}-\d{2}', text): return f'{text}-01'
    match = re.fullmatch(r'(\d{4})-?Q([1-4])', text)
    return f'{match[1]}-{3 * int(match[2]) - 2:02d}-01' if match else None


def _step_back(obs: str, reference) -> str:
    """The observation one period before ``obs``, with the period implied by the reference."""
    day = pd.Timestamp(obs)
    text = str(reference).upper()
    if 'Q' in text: return (day - pd.DateOffset(months=3)).strftime('%Y-%m-%d')
    if re.fullmatch(r'\d{4}-\d{2}', text): return (day - pd.DateOffset(months=1)).strftime('%Y-%m-%d')
    return (day - timedelta(days=7)).strftime('%Y-%m-%d')


def _value(spec, series, obs, reference):
    current = series.get(obs)
    if current is None: return None
    if spec['calc'] == 'level': return current * spec.get('scale', 1)
    prior = series.get(_step_back(obs, reference))
    if prior is None: return None
    if spec['calc'] == 'change': return (current - prior) * spec.get('scale', 1)
    return (current / prior - 1) * 100 if prior else None


def _fmt(spec, value):
    if value is None: return None
    digits = spec.get('digits', 1)
    text = f'{value:.{digits}f}'
    if float(text) == 0: text = f'{0:.{digits}f}'                       # no '-0.0%'
    return text + spec.get('unit', '%' if spec['calc'] == 'pct' else '')


def official_cells(spec, reference, series, release_at, now) -> tuple[str | None, str | None]:
    """(Last, Actual) for one row from its FRED ``series`` ({ISO date: value})."""
    obs = observation_date(reference)
    if not spec or obs is None or not series: return None, None
    last = _fmt(spec, _value(spec, series, _step_back(obs, reference), reference))
    actual = _fmt(spec, _value(spec, series, obs, reference)) if now >= release_at else None
    return last, actual


def _read_cache(path):
    try: stored = json.loads(Path(path).read_text())
    except (OSError, ValueError): return {}
    series = stored.get('series') if isinstance(stored, dict) else None
    return series if isinstance(series, dict) else {}


def _api_key():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    return os.getenv('FRED_API_KEY')


def fetch_official(release_list, *, fetch=True, today: date | None = None, cache_path=CACHE_PATH,
                   get=None, api_key=None) -> tuple[dict[str, dict[str, float]], str | None]:
    """{FRED id: {ISO date: value}} for every ``fred`` entry, plus a notice string (or None).

    Each run with ``fetch`` asks FRED once per series; a series that fails keeps its cached
    copy. A connection error or timeout stops the remaining requests. Never raises."""
    ids = list(dict.fromkeys(e['fred']['id'] for e in release_list if e.get('fred')))
    series = _read_cache(cache_path)
    if not fetch or not ids: return series, None
    key = _api_key() if api_key is None else api_key
    if not key: return series, 'FRED_API_KEY not set; Last and Actual come from Nasdaq'
    get = get or requests.get
    start = ((today or date.today()) - timedelta(days=LOOKBACK_DAYS)).isoformat()
    failed, reason, fetched = [], None, False
    for position, fred_id in enumerate(ids):
        try:
            response = get(URL, params={'series_id': fred_id, 'api_key': key, 'file_type': 'json',
                                        'observation_start': start}, timeout=20)
            response.raise_for_status()
            observations = response.json()['observations']
            fresh = {}
            for row in observations:
                try: fresh[str(row['date'])] = float(row['value'])
                except (TypeError, ValueError): continue                   # '.' marks a missing value
            series[fred_id], fetched = fresh, True
        except (requests.ConnectionError, requests.Timeout) as exc:
            failed += ids[position:]
            reason = reason or f'{type(exc).__name__}'
            break
        except Exception as exc:                                           # one bad series: keep going
            failed.append(fred_id)
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            reason = reason or (f'HTTP {status}' if status else type(exc).__name__)
    if fetched:
        _write(cache_path, {'fetched_at': pd.Timestamp.now(tz='UTC').isoformat(), 'series': series})
    error = f"FRED unavailable for {', '.join(failed)} ({reason})" if failed else None
    return series, error
