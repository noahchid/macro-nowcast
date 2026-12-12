""""This week's releases": the Mon-Fri view and its pre-release nowcast snapshots.

``build_week_view`` is pure: every input (store, inflation calendar, Nasdaq rows, model
results, Fed target series, last snapshot) is passed in, and the new snapshot comes back
for the caller to save. Only ``load_snapshot`` and ``save_snapshot`` touch disk.

Snapshot rule: a Nowcast cell shows the value from the last run strictly before the
release. A run at or after the release never stores or shows a current value.

Production signals target the *current* calendar period (CPI on 2026-11-09 targets
2026-11 while October CPI prints 2026-11-10), so the matching value is usually emitted in
an earlier week. The state therefore keeps a cross-week ``periods`` map,
``'<system>|<period>' -> {system, target_period, value, captured_at}``, holding the last
value seen for each target period (never overwritten once that period's release is past)
and pruned after ``PERIOD_DAYS``. A row shows its reference period's entry only when it
was captured strictly before the release. ``nowcasts`` keeps the per-week FOMC snapshot.
"""
from copy import deepcopy
from datetime import date, datetime, timedelta
import json
import math
import re
from pathlib import Path

import pandas as pd

from inflation.data.release_calendar import _write, eastern
from shared.paths import DATA_PROC
from shared.release_calendar.nasdaq import match_rows, parse_value
from shared.release_calendar.official_values import official_cells
from shared.release_calendar.store import LABELS, events_between

SNAPSHOT_PATH = DATA_PROC/'weekly_releases_state.json'
SCHEMA_VERSION = 2
PERIOD_DAYS = 150                    # period values older than this are pruned
DAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
# Official release_id -> the calendar source named in a "date unconfirmed" notice.
SOURCE_LABEL = {'cpi': 'BLS CPI', 'ppi': LABELS['bls_ppi'], 'empsit': LABELS['bls_empsit'],
                'jolts': LABELS['bls_jolts'], 'gdp_advance': LABELS['bea'], 'gdp_second': LABELS['bea'],
                'gdp_third': LABELS['bea'], 'pio': LABELS['bea'], 'trade': LABELS['bea'],
                'retail_sales': LABELS['census'], 'durables': LABELS['census'],
                'housing_starts': LABELS['census'], 'indpro': LABELS['g17'], 'fomc': LABELS['fomc']}
# Signal -> Nowcast cell. Inflation signals are y/y against m/m rows (Ruling R1); payrolls
# arrive in thousands, claims as a count.
NOWCAST_FORMAT = {
    'cpi_headline_mom': lambda v: f'{v:.2f}%',
    'cpi_core_mom': lambda v: f'{v:.2f}%',
    'labor_payrolls': lambda v: f'{v:.0f}K',
    'labor_claims': lambda v: f'{v/1000:.0f}K',
    'labor_unemployment': lambda v: f'{v:.2f}%',
    'gdp': lambda v: f'{v:.1f}%',
}
FOMC_MARKET_KEY = 'fomc_market'      # snapshot key for the FOMC Cons. cell; 'fomc' holds the Nowcast
FOMC_KEYS = (FOMC_MARKET_KEY, 'fomc')


def load_snapshot(path=SNAPSHOT_PATH) -> dict | None:
    """The saved state (schema 1 is migrated), or None when missing, unreadable or unknown."""
    try: state = json.loads(Path(path).read_text())
    except (OSError, ValueError): return None
    return _upgrade(state)


def save_snapshot(state, path=SNAPSHOT_PATH) -> None:
    _write(path, state)


def _entries_ok(entries):
    return isinstance(entries, dict) and all(isinstance(v, dict) and 'value' in v and 'captured_at' in v
                                             for v in entries.values())


def _upgrade(state):
    """A schema-2 state, or None. Schema 1 keeps only its FOMC snapshot (its per-row values
    were keyed by row, not target period) and starts an empty ``periods`` map."""
    if not (isinstance(state, dict) and isinstance(state.get('week_of'), str) and _entries_ok(state.get('nowcasts'))):
        return None
    if state.get('schema_version') == 1:
        return {'schema_version': SCHEMA_VERSION, 'week_of': state['week_of'],
                'nowcasts': {k: v for k, v in state['nowcasts'].items() if k in FOMC_KEYS}, 'periods': {}}
    if state.get('schema_version') == SCHEMA_VERSION and _entries_ok(state.get('periods')):
        return state
    return None


def _field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _signals(results):
    """{signal.system: (target_period, point_estimate)} across every system's result."""
    found = {}
    for result in (results or {}).values():
        if not isinstance(result, dict): continue
        for signal in [*(result.get('signals') or []), *(result.get('release_signals') or [])]:
            system = _field(signal, 'system')
            if system: found[system] = (_field(signal, 'target_period'), _field(signal, 'point_estimate'))
    return found


def _period_key(system, period):
    """'gdp|2026Q3' for '2026-Q3' or the BEA parser's '2026Q3'; months and dates drop their dashes."""
    return f"{system}|{str(period).replace('-', '').upper()}"


def _release_times(store, inflation_state, release_list):
    """Period key -> earliest official release time, for every nowcast-bearing entry."""
    systems = {}
    for entry in release_list:
        if entry['nowcast'] in NOWCAST_FORMAT and entry.get('official'):
            systems.setdefault(entry['official'], set()).add(entry['nowcast'])
    events = [(e.get('release_id'), e.get('reference'), e.get('at'))
              for source in (store or {}).get('sources', {}).values() for e in source.get('events') or []]
    cpi = ((inflation_state or {}).get('sources', {}).get('cpi', {}).get('events') or {})
    events += [('cpi', month, stamp) for month, stamp in cpi.items()]
    times = {}
    for release_id, reference, stamp in events:
        if release_id not in systems or reference is None: continue
        try: release_at = eastern(stamp)
        except (TypeError, ValueError): continue
        for system in systems[release_id]:
            key = _period_key(system, reference)
            times[key] = min(times.get(key, release_at), release_at)
    return times


def _number(value):
    try: value = float(value)
    except (TypeError, ValueError): return None
    return value if math.isfinite(value) else None


def _clock(at):
    return f'{at.hour % 12 or 12}:{at.minute:02d}'


def _nasdaq_clock(row):
    """Nasdaq's 'HH:MM' time, or None for 'Tentative', 'All Day', blank and the like."""
    time = row.get('time')
    return time if isinstance(time, str) and re.fullmatch(r'([01]?\d|2[0-3]):[0-5]\d', time) else None


def _nasdaq_at(row):
    return eastern(pd.Timestamp(f"{row['et_date']} {_nasdaq_clock(row) or '00:00'}"))


def _week_ending_before(day):
    """The Saturday that ends the week a claims print released on ``day`` covers."""
    return (day - timedelta(days=(day.weekday() - 5) % 7 or 7)).isoformat()


def _direction(actual, consensus):
    a, c = parse_value(actual), parse_value(consensus)
    if a is None or c is None or a == c: return None
    return 'up' if a > c else 'down'


def _favourite(view):
    probs = (view or {}).get('probabilities')
    if not isinstance(probs, dict) or not probs: return None
    clean = {k: _number(v) for k, v in probs.items()}
    if any(v is None for v in clean.values()): return None
    return clean


def _fmt_call(probs):
    if not probs: return None
    call = max(probs, key=probs.get)
    return f'{call} {probs[call]:.0%}'


def _rates(fed_rates):
    if fed_rates is None: return []
    pairs = [(pd.Timestamp(k).date(), _number(v)) for k, v in fed_rates.items()]
    return sorted((d, v) for d, v in pairs if v is not None)


def _snapshot(nowcasts, key, current, now, release_at):
    """Store ``current`` while the release is ahead; afterwards only the stored value is shown."""
    if now < release_at and current is not None:
        nowcasts[key] = {'value': current, 'captured_at': now.isoformat()}
        return current
    return nowcasts[key]['value'] if key in nowcasts else None


def _fomc_cells(release_at, results, fed_rates, nowcasts, now):
    meeting = release_at.date()
    fed = (results or {}).get('fed') or {}
    views = fed.get('views') or {}
    same_meeting = fed.get('meeting_date') in (None, meeting.isoformat())
    market = _favourite(views.get('market')) if same_meeting else None
    observed = _favourite(views.get('observed')) if same_meeting else None
    consensus = _fmt_call(_snapshot(nowcasts, FOMC_MARKET_KEY, market, now, release_at))
    nowcast = _fmt_call(_snapshot(nowcasts, 'fomc', observed, now, release_at))
    rates = _rates(fed_rates)
    before = [v for d, v in rates if d < meeting]
    upper = before[-1] if before else None
    last = f'{upper-0.25:.2f}–{upper:.2f}%' if upper is not None else None
    actual = None
    # Like the Fed monitor's postmortem: the first target observation after the decision day.
    after = [v for d, v in rates if meeting < d <= meeting + timedelta(days=4)]
    if now >= release_at and upper is not None and after:
        move = round((after[0] - upper) * 100)
        actual = 'hold' if move == 0 else f'+{move}bp' if move > 0 else f'−{-move}bp'
    return last, consensus, nowcast, actual


def build_week_view(today: date, now: datetime, store: dict, inflation_state: dict, nasdaq_rows: list,
                    nasdaq_error: str | None, release_list: list, results: dict, snapshot_state: dict | None,
                    *, fed_rates=None, official_values=None, official_error=None) -> tuple[dict, dict]:
    """The Mon-Fri view containing ``today`` and the updated nowcast snapshot.

    ``fed_rates`` is the Fed target upper bound by date (``fed.live.load_series(...)[0]['rate']``
    or a ``{date: value}`` mapping); without it the FOMC Last and Actual cells are blank.
    ``official_values`` is ``{FRED id: {ISO date: value}}`` from ``official_values.fetch_official``:
    a row with a ``fred`` entry takes Last and Actual from it, falling back to Nasdaq's.
    ``official_error`` is that fetch's notice.
    """
    now = eastern(now)
    monday = today - timedelta(days=today.weekday())
    start = eastern(pd.Timestamp(monday)); end = eastern(pd.Timestamp(monday + timedelta(days=5)))
    week_of = monday.isoformat()
    previous = _upgrade(deepcopy(snapshot_state))
    nowcasts = previous['nowcasts'] if previous and previous['week_of'] == week_of else {}
    cutoff = now - pd.Timedelta(days=PERIOD_DAYS)
    periods = {}
    for key, item in (previous['periods'] if previous else {}).items():
        try: captured = eastern(item['captured_at'])
        except (TypeError, ValueError): continue
        if captured >= cutoff: periods[key] = item

    official = {}
    for event in events_between(store, start, end):
        official.setdefault(event['release_id'], {'reference': event['reference'], 'at': eastern(event['at'])})
    cpi = sorted((eastern(stamp), month) for month, stamp in
                 ((inflation_state or {}).get('sources', {}).get('cpi', {}).get('events') or {}).items()
                 if start <= eastern(stamp) < end)
    if cpi: official['cpi'] = {'reference': cpi[0][1], 'at': cpi[0][0]}

    matched = match_rows(nasdaq_rows or [], release_list)
    groups = {}
    for entry in release_list: groups.setdefault(tuple(sorted(entry['nasdaq_names'])), []).append(entry)
    signals = _signals(results)

    release_times = _release_times(store, inflation_state, release_list)
    rows, pending, unconfirmed = [], [], {}
    for order, entry in enumerate(release_list):
        quote = matched.get(entry['id'])
        label, flagged = entry['label'], False
        if entry['date_source'] == 'nasdaq':
            if quote is None: continue
            release_at = _nasdaq_at(quote)
            reference = _week_ending_before(release_at.date()) if entry['nowcast'] == 'labor_claims' else None
        elif entry['official'] in official:
            release_at, reference = official[entry['official']]['at'], official[entry['official']]['reference']
        else:
            group = groups[tuple(sorted(entry['nasdaq_names']))]
            # Entries sharing one Nasdaq name (GDP estimates): the officially dated one owns the
            # row; with none dated, one unconfirmed row under the shared part of the label.
            if quote is None or any(e['official'] in official for e in group) or entry is not group[0]: continue
            release_at, reference, flagged = _nasdaq_at(quote), None, True
            if len(group) > 1: label = label.split(',')[0]
            unconfirmed.setdefault(SOURCE_LABEL.get(entry['official'], entry['official']), []).append(label)
        if entry['nowcast'] == 'fed':
            last, consensus, nowcast, actual = _fomc_cells(release_at, results, fed_rates, nowcasts, now)
            direction = None
        else:
            last, consensus, actual = (quote['previous'], quote['consensus'], quote['actual']) if quote else (None,) * 3
            if entry.get('fred'):
                fred_last, fred_actual = official_cells(entry['fred'], reference,
                                                        (official_values or {}).get(entry['fred']['id']), release_at, now)
                last, actual = fred_last or last, fred_actual or actual
            nowcast = None
            if entry['nowcast'] in NOWCAST_FORMAT and reference is not None:
                key = _period_key(entry['nowcast'], reference)
                release_times[key] = min(release_times.get(key, release_at), release_at)
                pending.append((len(rows), entry['nowcast'], key, release_at))
            direction = _direction(actual, consensus)
        day = release_at.date()
        from_nasdaq = entry['date_source'] == 'nasdaq' or flagged
        clock = _clock(release_at) if not from_nasdaq or _nasdaq_clock(quote) else None
        rows.append((release_at, order, {
            'id': entry['id'], 'day': DAYS[day.weekday()], 'date': day.isoformat(), 'time': clock,
            'label': label, 'last': last, 'consensus': consensus, 'nowcast': nowcast, 'actual': actual,
            'direction': direction, 'unconfirmed': flagged, 'is_today': day == today, 'is_past': day < today}))

    # Record this run's values by target period; a period whose release is already out keeps
    # its pre-release value. Then each row shows its period's value if captured before release.
    for system, (target, value) in signals.items():
        value = _number(value)
        if system not in NOWCAST_FORMAT or target is None or value is None: continue
        key = _period_key(system, target)
        if key in release_times and now >= release_times[key]: continue
        periods[key] = {'system': system, 'target_period': str(target), 'value': value, 'captured_at': now.isoformat()}
    for index, system, key, release_at in pending:
        item = periods.get(key)
        if item is not None and eastern(item['captured_at']) < release_at:
            shown = _number(item['value'])
            if shown is not None: rows[index][2]['nowcast'] = NOWCAST_FORMAT[system](shown)

    notices = []
    if nasdaq_error:
        notices.append(f'Weekly releases: {nasdaq_error}; consensus may be blank, '
                       'and Nasdaq-dated rows (claims, ISM, UMich) may be missing.')
    if official_error:
        notices.append(f'Weekly releases: {official_error}; Last and Actual for those releases come from Nasdaq.')
    for source, labels in unconfirmed.items():
        notices.append(f"{source} calendar: no verified date this week for {', '.join(labels)}; "
                       "shown from Nasdaq's listing, date unconfirmed (†).")
    view = {'week_of': week_of, 'rows': [r for _, _, r in sorted(rows, key=lambda t: (t[0], t[1]))],
            'notices': notices}
    return view, {'schema_version': SCHEMA_VERSION, 'week_of': week_of, 'nowcasts': nowcasts, 'periods': periods}
