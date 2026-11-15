""""This week's releases": the Mon-Fri view and its pre-release nowcast snapshots.

``build_week_view`` is pure: every input (store, inflation calendar, Nasdaq rows, model
results, Fed target series, last snapshot) is passed in, and the new snapshot comes back
for the caller to save. Only ``load_snapshot`` and ``save_snapshot`` touch disk.

Snapshot rule: a Nowcast cell shows the value from the last run strictly before the
release. A run at or after the release never stores or shows a current value, so a week
whose first run comes after a print shows no nowcast for it.
"""
from copy import deepcopy
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path

import pandas as pd

from inflation.data.release_calendar import _write, eastern
from shared.paths import DATA_PROC
from shared.release_calendar.nasdaq import match_rows, parse_value
from shared.release_calendar.store import LABELS, events_between

SNAPSHOT_PATH = DATA_PROC/'weekly_releases_state.json'
SCHEMA_VERSION = 1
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
    'inflation_headline': lambda v: f'{v:.2f} y/y',
    'inflation_core': lambda v: f'{v:.2f} y/y',
    'labor_payrolls': lambda v: f'{v:.0f}K',
    'labor_claims': lambda v: f'{v/1000:.0f}K',
    'labor_unemployment': lambda v: f'{v:.2f}%',
    'gdp': lambda v: f'{v:.1f}%',
}
FOMC_MARKET_KEY = 'fomc_market'      # snapshot key for the FOMC Cons. cell; 'fomc' holds the Nowcast


def load_snapshot(path=SNAPSHOT_PATH) -> dict | None:
    """The saved state, or None when it is missing, unreadable or not schema 1."""
    try: state = json.loads(Path(path).read_text())
    except (OSError, ValueError): return None
    return state if _valid_snapshot(state) else None


def save_snapshot(state, path=SNAPSHOT_PATH) -> None:
    _write(path, state)


def _valid_snapshot(state):
    return (isinstance(state, dict) and state.get('schema_version') == SCHEMA_VERSION
            and isinstance(state.get('week_of'), str) and isinstance(state.get('nowcasts'), dict)
            and all(isinstance(v, dict) and 'value' in v and 'captured_at' in v for v in state['nowcasts'].values()))


def _field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _signals(results):
    """{signal.system: (target_period, point_estimate)} across every system's result."""
    found = {}
    for result in (results or {}).values():
        if not isinstance(result, dict): continue
        for signal in result.get('signals') or []:
            system = _field(signal, 'system')
            if system: found[system] = (_field(signal, 'target_period'), _field(signal, 'point_estimate'))
    return found


def _same_period(a, b):
    """'2026-Q3' matches the BEA parser's '2026Q3'; months and dates compare as written."""
    return a is not None and b is not None and str(a).replace('-', '').upper() == str(b).replace('-', '').upper()


def _number(value):
    try: value = float(value)
    except (TypeError, ValueError): return None
    return value if math.isfinite(value) else None


def _clock(at):
    return f'{at.hour % 12 or 12}:{at.minute:02d}'


def _nasdaq_at(row):
    return eastern(pd.Timestamp(f"{row['et_date']} {row['time'] or '00:00'}"))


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
                    *, fed_rates=None) -> tuple[dict, dict]:
    """The Mon-Fri view containing ``today`` and the updated nowcast snapshot.

    ``fed_rates`` is the Fed target upper bound by date (``fed.live.load_series(...)[0]['rate']``
    or a ``{date: value}`` mapping); without it the FOMC Last and Actual cells are blank.
    """
    now = eastern(now)
    monday = today - timedelta(days=today.weekday())
    start = eastern(pd.Timestamp(monday)); end = eastern(pd.Timestamp(monday + timedelta(days=5)))
    week_of = monday.isoformat()
    keep = _valid_snapshot(snapshot_state) and snapshot_state['week_of'] == week_of
    nowcasts = deepcopy(snapshot_state['nowcasts']) if keep else {}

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

    rows, unconfirmed = [], {}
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
            current = None
            if entry['nowcast'] in NOWCAST_FORMAT and reference is not None:
                period, value = signals.get(entry['nowcast'], (None, None))
                if _same_period(period, reference): current = _number(value)
            shown = _snapshot(nowcasts, entry['id'], current, now, release_at)
            nowcast = NOWCAST_FORMAT[entry['nowcast']](shown) if shown is not None else None
            direction = _direction(actual, consensus)
        day = release_at.date()
        from_nasdaq = entry['date_source'] == 'nasdaq' or flagged
        clock = _clock(release_at) if not from_nasdaq or quote['time'] else None
        rows.append((release_at, order, {
            'id': entry['id'], 'day': DAYS[day.weekday()], 'date': day.isoformat(), 'time': clock,
            'label': label, 'last': last, 'consensus': consensus, 'nowcast': nowcast, 'actual': actual,
            'direction': direction, 'unconfirmed': flagged, 'is_today': day == today, 'is_past': day < today}))

    notices = []
    if nasdaq_error:
        notices.append(f'Weekly releases: {nasdaq_error}; Last, Cons. and Actual may be blank, '
                       'and Nasdaq-dated rows (claims, ISM, UMich) may be missing.')
    for source, labels in unconfirmed.items():
        notices.append(f"{source} calendar: no verified date this week for {', '.join(labels)}; "
                       "shown from Nasdaq's listing, date unconfirmed (†).")
    view = {'week_of': week_of, 'rows': [r for _, _, r in sorted(rows, key=lambda t: (t[0], t[1]))],
            'notices': notices}
    return view, {'schema_version': SCHEMA_VERSION, 'week_of': week_of, 'nowcasts': nowcasts}
