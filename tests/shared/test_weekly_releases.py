from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

from shared.release_calendar.nasdaq import load_release_list
from shared.release_calendar.weekly import SNAPSHOT_PATH, build_week_view, load_snapshot, save_snapshot
from shared.signal import MacroSignal

ET = ZoneInfo('America/New_York')
LIST = load_release_list()


def at(text): return datetime.fromisoformat(text).replace(tzinfo=ET)


def ev(release_id, reference, stamp, source):
    return {'release_id': release_id, 'reference': reference, 'at': stamp, 'source': source}


def store(*events):
    sources = {}
    for e in events: sources.setdefault(e['source'], {'events': []})['events'].append(e)
    return {'schema_version': 1, 'sources': sources}


def nq(name, et_date, time, actual=None, consensus=None, previous=None):
    return {'name': name, 'et_date': et_date, 'time': time, 'actual': actual, 'consensus': consensus, 'previous': previous}


def sig(system, target, value):
    return MacroSignal(schema_version='1', system=system, date='2026-11-09', target_period=target,
                       point_estimate=value, ci_lower=value - 1, ci_upper=value + 1)


INFLATION = {'schema_version': 1, 'sources': {
    'cpi': {'events': {'2026-09': '2026-10-15T08:30:00-04:00', '2026-10': '2026-11-10T08:30:00-05:00'}},
    'pce': {'events': {'2026-09': '2026-10-30T08:30:00-04:00'}}}}
CPI_WEEK_STORE = store(ev('ppi', '2026-10', '2026-11-11T08:30:00-05:00', 'bls_ppi'))
CPI_WEEK_ROWS = [
    nq('CPI', '2026-11-10', '08:30', '0.4%', '0.3%', '0.6%'),
    nq('Core CPI', '2026-11-10', '08:30', '0.2%', '0.2%', '0.3%'),
    nq('PPI', '2026-11-11', '08:30', '-0.1%', '0.2%', '0.3%'),
    nq('Initial Jobless Claims', '2026-11-12', '08:30', None, '194K', '191K'),
    nq('Michigan Consumer Sentiment', '2026-11-13', '10:00', None, '50.5', '50.3'),
]


def results(inflation=3.0, core=2.7, claims=(None, None)):
    signals = [sig('inflation_headline', '2026-10', inflation), sig('inflation_core', '2026-10', core)]
    out = {'inflation': {'signals': signals}, 'labor': {'signals': []}, 'gdp': {'signals': []}}
    if claims[0]: out['labor']['signals'].append(sig('labor_claims', claims[0], claims[1]))
    return out


def build(today, now, *, st=CPI_WEEK_STORE, rows=CPI_WEEK_ROWS, err=None, res=None, snap=None, **kw):
    return build_week_view(today, now, st, INFLATION, rows, err, LIST, res if res is not None else results(), snap, **kw)


def by_id(view): return {r['id']: r for r in view['rows']}


def test_rows_for_cpi_week_sorted_and_flagged():
    view, _ = build(date(2026, 11, 11), at('2026-11-11T09:45'))
    assert view['week_of'] == '2026-11-09'
    assert [r['id'] for r in view['rows']] == ['cpi', 'core_cpi', 'ppi', 'claims', 'umich']
    cpi, core, ppi, claims, umich = view['rows']
    assert (cpi['day'], cpi['date'], cpi['time'], cpi['label']) == ('Tue', '2026-11-10', '8:30', 'CPI, m/m')
    assert (cpi['last'], cpi['consensus'], cpi['actual'], cpi['direction']) == ('0.6%', '0.3%', '0.4%', 'up')
    assert core['direction'] is None                      # equal to consensus
    assert ppi['direction'] == 'down'
    assert claims['actual'] is None and claims['direction'] is None
    assert (umich['day'], umich['time']) == ('Fri', '10:00')
    assert cpi['is_past'] and not cpi['is_today']
    assert ppi['is_today'] and not ppi['is_past']
    assert not claims['is_today'] and not claims['is_past']
    assert not any(r['unconfirmed'] for r in view['rows'])
    assert view['notices'] == []
    assert set(cpi) == {'id', 'day', 'date', 'time', 'label', 'last', 'consensus', 'nowcast', 'actual',
                        'direction', 'unconfirmed', 'is_today', 'is_past'}


def test_nowcast_snapshot_never_post_release():
    # First run of the week is Wednesday 09:45, after Tuesday's CPI: no pre-release run exists.
    view, state = build(date(2026, 11, 11), at('2026-11-11T09:45'), res=results(claims=('2026-11-07', 201635.5)))
    rows = by_id(view)
    assert rows['cpi']['nowcast'] is None and rows['core_cpi']['nowcast'] is None
    assert 'cpi' not in state['nowcasts'] and 'core_cpi' not in state['nowcasts']
    assert rows['claims']['nowcast'] == '202K'             # still pre-release: captured
    assert state['nowcasts']['claims']['value'] == 201635.5
    assert state['nowcasts']['claims']['captured_at'].startswith('2026-11-11T09:45')
    assert rows['ppi']['nowcast'] is None and rows['umich']['nowcast'] is None


def test_snapshot_kept_after_release():
    _, monday = build(date(2026, 11, 9), at('2026-11-09T09:45'), res=results(inflation=3.0))
    assert monday['week_of'] == '2026-11-09' and monday['nowcasts']['cpi']['value'] == 3.0
    _, tuesday = build(date(2026, 11, 10), at('2026-11-10T08:00'), res=results(inflation=3.2), snap=monday)
    assert tuesday['nowcasts']['cpi']['value'] == 3.2  # a later pre-release run overwrites
    view, wednesday = build(date(2026, 11, 11), at('2026-11-11T09:45'), res=results(inflation=3.9, core=2.1),
                            snap=tuesday)
    rows = by_id(view)
    assert rows['cpi']['nowcast'] == '3.20 y/y'
    assert rows['core_cpi']['nowcast'] == '2.70 y/y'
    assert wednesday['nowcasts']['cpi'] == tuesday['nowcasts']['cpi']
    assert monday['nowcasts']['cpi']['value'] == 3.0   # input state not mutated


def test_snapshot_needs_matching_reference_month():
    res = results()
    res['inflation']['signals'] = [sig('inflation_headline', '2026-11', 3.0)]
    view, state = build(date(2026, 11, 9), at('2026-11-09T09:45'), res=res)
    assert by_id(view)['cpi']['nowcast'] is None and 'cpi' not in state['nowcasts']


def test_claims_nowcast_requires_matching_week_ending():
    now = at('2026-11-11T09:45')
    view, _ = build(date(2026, 11, 11), now, res=results(claims=('2026-11-14', 201635.5)))
    assert by_id(view)['claims']['nowcast'] is None
    view, _ = build(date(2026, 11, 11), now, res=results(claims=('2026-11-07', 201635.5)))
    assert by_id(view)['claims']['nowcast'] == '202K'


def test_nasdaq_failure_keeps_official_rows():
    view, _ = build(date(2026, 11, 11), at('2026-11-11T09:45'), rows=[],
                    err='Nasdaq calendar unavailable for 2026-11-10: HTTP 403')
    assert [r['id'] for r in view['rows']] == ['cpi', 'core_cpi', 'ppi']
    for r in view['rows']:
        assert r['last'] is None and r['consensus'] is None and r['actual'] is None and r['direction'] is None
        assert not r['unconfirmed']
    assert by_id(view)['ppi']['time'] == '8:30'
    assert len(view['notices']) == 1 and 'HTTP 403' in view['notices'][0]


def test_unconfirmed_mark_and_notice():
    week_store = store(ev('housing_starts', '2026-10', '2026-11-18T08:30:00-05:00', 'census'))
    rows = [nq('Retail Sales', '2026-11-17', '08:30', None, '0.2%', '0.8%'),
            nq('Durable Goods Orders', '2026-11-19', '08:30', None, '0.5%', '0.1%'),
            nq('Housing Starts', '2026-11-18', '08:30', None, '1.250M', '1.221M'),
            nq('PPI', '2026-11-20', '08:30', None, '0.1%', '0.2%')]
    view, _ = build(date(2026, 11, 16), at('2026-11-16T09:45'), st=week_store, rows=rows)
    got = by_id(view)
    assert [r['id'] for r in view['rows']] == ['retail_sales', 'housing_starts', 'durables', 'ppi']
    assert got['retail_sales']['unconfirmed'] and got['durables']['unconfirmed'] and got['ppi']['unconfirmed']
    assert not got['housing_starts']['unconfirmed']
    assert (got['retail_sales']['day'], got['retail_sales']['time'], got['retail_sales']['consensus']) == ('Tue', '8:30', '0.2%')
    assert len(view['notices']) == 2                    # one line per source
    census = next(n for n in view['notices'] if n.startswith('Census'))
    assert 'Retail sales, m/m' in census and 'Durable goods orders' in census and 'Housing starts' not in census
    assert any(n.startswith('BLS PPI') and 'PPI, m/m' in n for n in view['notices'])


def test_gdp_estimates_pick_the_official_one_and_nowcast_advance_only():
    rows = [nq('GDP', '2026-11-25', '08:30', None, '3.9%', '3.8%')]
    res = {'gdp': {'signals': [sig('gdp', '2026-Q3', 2.376)]}}
    second = store(ev('gdp_second', '2026Q3', '2026-11-25T08:30:00-05:00', 'bea'))
    view, _ = build(date(2026, 11, 23), at('2026-11-23T09:45'), st=second, rows=rows, res=res)
    assert [(r['id'], r['label'], r['nowcast']) for r in view['rows']] == [('gdp_second', 'GDP, second est.', None)]
    advance = store(ev('gdp_advance', '2026Q3', '2026-11-25T08:30:00-05:00', 'bea'))
    view, state = build(date(2026, 11, 23), at('2026-11-23T09:45'), st=advance, rows=rows, res=res)
    assert [(r['id'], r['nowcast'], r['consensus']) for r in view['rows']] == [('gdp_advance', '2.4%', '3.9%')]
    assert state['nowcasts']['gdp_advance']['value'] == 2.376
    view, _ = build(date(2026, 11, 23), at('2026-11-23T09:45'), st=store(), rows=rows, res=res)
    assert [(r['label'], r['unconfirmed'], r['nowcast']) for r in view['rows']] == [('GDP', True, None)]
    assert len(view['notices']) == 1 and view['notices'][0].startswith('BEA')


def test_payrolls_and_unemployment_formats():
    st = store(ev('empsit', '2026-10', '2026-11-06T08:30:00-05:00', 'bls_empsit'))
    res = {'labor': {'signals': [{'system': 'labor_payrolls', 'target_period': '2026-10', 'point_estimate': 179.045},
                                 {'system': 'labor_unemployment', 'target_period': '2026-10', 'point_estimate': 4.1082}]}}
    view, _ = build(date(2026, 11, 2), at('2026-11-02T09:45'), st=st, rows=[], res=res)
    got = by_id(view)
    assert got['payrolls']['nowcast'] == '179K' and got['unemployment']['nowcast'] == '4.11%'
    assert got['payrolls']['day'] == 'Fri'


FOMC_STORE = store(ev('fomc', '2026-12', '2026-12-09T14:00:00-05:00', 'fomc'))
FOMC_ROWS = [nq('Fed Interest Rate Decision', '2026-12-09', '13:00', None, '4.25%', '4.00%')]


def fed(meeting, market, observed):
    return {'fed': {'meeting_date': meeting, 'views': {
        'market': {'available': True, 'probabilities': market},
        'observed': {'available': True, 'probabilities': observed},
        'nowcast': {'available': False, 'reason': 'n/a'}}}}


def test_fomc_row_fields():
    res = fed('2026-12-09', {'cut': 0.0, 'hold': 0.0, 'hike': 1.0}, {'cut': 0.03, 'hold': 0.2, 'hike': 0.77})
    rates = pd.Series([4.0, 4.0], index=pd.to_datetime(['2026-12-07', '2026-12-08']))
    view, state = build(date(2026, 12, 8), at('2026-12-08T09:45'), st=FOMC_STORE, rows=FOMC_ROWS, res=res,
                        fed_rates=rates)
    (row,) = view['rows']
    assert (row['id'], row['label'], row['day'], row['time']) == ('fomc', 'FOMC decision', 'Wed', '2:00')
    assert (row['last'], row['consensus'], row['nowcast'], row['actual'], row['direction']) == \
        ('3.75–4.00%', 'hike 100%', 'hike 77%', None, None)
    # Decision day evening: decided, but no post-decision target observation yet.
    later = fed('2027-01-27', {'cut': 0.6, 'hold': 0.4, 'hike': 0.0}, {'cut': 0.1, 'hold': 0.9, 'hike': 0.0})
    view, _ = build(date(2026, 12, 9), at('2026-12-09T15:00'), st=FOMC_STORE, rows=FOMC_ROWS, res=later,
                    snap=state, fed_rates=rates)
    assert view['rows'][0]['actual'] is None and view['rows'][0]['nowcast'] == 'hike 77%'
    # Next day the target shows the change; the monitor has moved on to the next meeting.
    after = pd.concat([rates, pd.Series([4.25], index=pd.to_datetime(['2026-12-10']))])
    view, _ = build(date(2026, 12, 10), at('2026-12-10T09:45'), st=FOMC_STORE, rows=FOMC_ROWS, res=later,
                    snap=state, fed_rates=after)
    (row,) = view['rows']
    assert (row['last'], row['consensus'], row['nowcast'], row['actual']) == ('3.75–4.00%', 'hike 100%', 'hike 77%', '+25bp')


def test_fomc_cut_hold_and_missing_inputs():
    rates = {'2026-12-08': 4.0, '2026-12-10': 3.75}
    res = {'fed': {'meeting_date': '2026-12-09', 'views': {'market': {'available': False, 'reason': 'x'},
                                                           'observed': {'probabilities': {'cut': 0.5, 'hold': 0.4, 'hike': 0.1}}}}}
    view, _ = build(date(2026, 12, 10), at('2026-12-10T09:45'), st=FOMC_STORE, rows=[], res=res, fed_rates=rates)
    row = view['rows'][0]
    assert row['actual'] == '−25bp' and row['consensus'] is None and row['nowcast'] is None   # no pre-release snapshot
    view, _ = build(date(2026, 12, 10), at('2026-12-10T09:45'), st=FOMC_STORE, rows=[], res=res,
                    fed_rates={'2026-12-08': 4.0, '2026-12-10': 4.0})
    assert view['rows'][0]['actual'] == 'hold'
    view, _ = build(date(2026, 12, 8), at('2026-12-08T09:45'), st=FOMC_STORE, rows=[], res={})
    row = view['rows'][0]
    assert (row['last'], row['consensus'], row['nowcast'], row['actual']) == (None, None, None, None)
    # A monitor record for another meeting never fills this week's row.
    view, _ = build(date(2026, 12, 8), at('2026-12-08T09:45'), st=FOMC_STORE, rows=[],
                    res=fed('2027-01-27', {'cut': 0, 'hold': 1, 'hike': 0}, {'cut': 0, 'hold': 1, 'hike': 0}))
    assert view['rows'][0]['consensus'] is None and view['rows'][0]['nowcast'] is None


def test_new_week_resets_snapshot():
    old = {'schema_version': 1, 'week_of': '2026-11-02',
           'nowcasts': {'cpi': {'value': 9.9, 'captured_at': '2026-11-06T09:45:00-05:00'},
                        'claims': {'value': 1.0, 'captured_at': '2026-11-04T09:45:00-05:00'}}}
    view, state = build(date(2026, 11, 11), at('2026-11-11T09:45'), snap=old)
    assert state['week_of'] == '2026-11-09' and state['schema_version'] == 1
    assert 'cpi' not in state['nowcasts'] and 'claims' not in state['nowcasts']
    assert by_id(view)['cpi']['nowcast'] is None


def test_weekend_uses_the_week_just_ended_and_empty_week():
    view, state = build(date(2026, 11, 14), at('2026-11-14T09:45'))
    assert view['week_of'] == '2026-11-09' and state['week_of'] == '2026-11-09'
    view, _ = build(date(2026, 11, 30), at('2026-11-30T09:45'), st=store(), rows=[])
    assert view == {'week_of': '2026-11-30', 'rows': [], 'notices': []}


def test_snapshot_round_trip(tmp_path):
    path = tmp_path/'nested'/'weekly_releases_state.json'
    assert load_snapshot(path) is None
    state = {'schema_version': 1, 'week_of': '2026-11-09',
             'nowcasts': {'cpi': {'value': 3.2, 'captured_at': '2026-11-10T08:00:00-05:00'}}}
    save_snapshot(state, path)
    assert load_snapshot(path) == state
    assert not path.with_suffix('.json.tmp').exists()
    path.write_text('{broken')
    assert load_snapshot(path) is None
    path.write_text('{"schema_version": 2, "week_of": "2026-11-09", "nowcasts": {}}')
    assert load_snapshot(path) is None
    assert SNAPSHOT_PATH.name == 'weekly_releases_state.json' and SNAPSHOT_PATH.parent.name == 'processed'
