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


def sig(system, target, value, day='2026-11-09'):
    return MacroSignal(schema_version='1.0', system=system, date=day, target_period=target,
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


def results(inflation=3.86, core=2.71, target='2026-11', claims=(None, None)):
    """Production-shaped: inflation signals target the run's own calendar month, so in the
    CPI week (October CPI out 2026-11-10) they target 2026-11, never the released month."""
    signals = [sig('cpi_headline_mom', target, inflation), sig('cpi_core_mom', target, core)]
    out = {'inflation': {'signals': [], 'release_signals': [
        {'system': s.system, 'target_period': s.target_period, 'point_estimate': s.point_estimate}
        for s in signals]}, 'labor': {'signals': []}, 'gdp': {'signals': []}}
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


def period(state, system, target):
    return state['periods'][f"{system}|{target.replace('-', '').upper()}"]


def october_state():
    """The state left by the last October-targeted runs (Thu 10-29 and Fri 10-30, week of 10-26)."""
    _, state = build(date(2026, 10, 29), at('2026-10-29T17:00'), rows=[], res=results(3.60, 2.55, '2026-10'))
    _, state = build(date(2026, 10, 30), at('2026-10-30T17:00'), rows=[], res=results(3.71, 2.62, '2026-10'),
                     snap=state)
    return state


def test_cpi_row_shows_last_pre_release_value_from_an_earlier_week():
    state = october_state()
    assert period(state, 'cpi_headline_mom', '2026-10')['value'] == 3.71   # later pre-release run wins
    assert period(state, 'cpi_headline_mom', '2026-10')['captured_at'].startswith('2026-10-30T17:00')
    # CPI week: every run targets 2026-11, yet the October CPI row shows the October value.
    view, monday = build(date(2026, 11, 9), at('2026-11-09T17:00'), res=results(), snap=state)
    rows = by_id(view)
    assert rows['cpi']['nowcast'] == '3.71%' and rows['core_cpi']['nowcast'] == '2.62%'
    assert period(monday, 'cpi_headline_mom', '2026-11')['value'] == 3.86
    view, wednesday = build(date(2026, 11, 11), at('2026-11-11T17:00'), res=results(inflation=3.9), snap=monday)
    assert by_id(view)['cpi']['nowcast'] == '3.71%'
    assert period(wednesday, 'cpi_headline_mom', '2026-10') == period(state, 'cpi_headline_mom', '2026-10')
    assert 'cpi_headline_mom|202611' not in state['periods']                  # input state not mutated


def test_nowcast_never_post_release():
    # No run ever targeted October before the print: the CPI cell is a dot.
    view, state = build(date(2026, 11, 11), at('2026-11-11T09:45'), res=results(claims=('2026-11-07', 201635.5)))
    rows = by_id(view)
    assert rows['cpi']['nowcast'] is None and rows['core_cpi']['nowcast'] is None
    assert 'cpi_headline_mom|202610' not in state['periods']
    assert rows['claims']['nowcast'] == '202K'             # still pre-release: captured
    assert period(state, 'labor_claims', '2026-11-07')['value'] == 201635.5
    assert period(state, 'labor_claims', '2026-11-07')['captured_at'].startswith('2026-11-11T09:45')
    assert rows['ppi']['nowcast'] is None and rows['umich']['nowcast'] is None


def test_value_captured_at_or_after_release_is_never_shown():
    def stored(captured_at):
        return {'schema_version': 2, 'week_of': '2026-11-09', 'nowcasts': {}, 'periods': {
            'cpi_headline_mom|202610': {'system': 'cpi_headline_mom', 'target_period': '2026-10',
                                          'value': 9.9, 'captured_at': captured_at}}}
    now = at('2026-11-11T09:45')
    view, _ = build(date(2026, 11, 11), now, snap=stored('2026-11-10T08:30:00-05:00'))
    assert by_id(view)['cpi']['nowcast'] is None
    view, _ = build(date(2026, 11, 11), now, snap=stored('2026-11-10T08:29:00-05:00'))
    assert by_id(view)['cpi']['nowcast'] == '9.90%'


def test_post_release_run_never_overwrites_the_pre_release_value():
    state = october_state()
    # A run after the print that (unusually) still targets October must not replace 3.71.
    view, after = build(date(2026, 11, 11), at('2026-11-11T09:45'), res=results(9.9, 9.9, '2026-10'), snap=state)
    assert by_id(view)['cpi']['nowcast'] == '3.71%'
    assert period(after, 'cpi_headline_mom', '2026-10')['value'] == 3.71
    # Also when the release is known only from the official store, outside the run's week.
    _, later = build(date(2026, 11, 18), at('2026-11-18T09:45'), st=store(), rows=[],
                     res=results(9.9, 9.9, '2026-10'), snap=state)
    assert period(later, 'cpi_headline_mom', '2026-10')['value'] == 3.71


def test_current_period_value_is_recorded_but_not_shown_for_the_released_month():
    view, state = build(date(2026, 11, 9), at('2026-11-09T09:45'))
    assert by_id(view)['cpi']['nowcast'] is None
    assert period(state, 'cpi_headline_mom', '2026-11')['value'] == 3.86


def test_old_period_entries_are_pruned():
    old = {'schema_version': 2, 'week_of': '2026-11-02', 'nowcasts': {}, 'periods': {
        'gdp|2026Q1': {'system': 'gdp', 'target_period': '2026-Q1', 'value': 1.0, 'captured_at': '2026-05-01T17:00:00-04:00'},
        'gdp|2026Q2': {'system': 'gdp', 'target_period': '2026-Q2', 'value': 2.0, 'captured_at': '2026-07-01T17:00:00-04:00'}}}
    _, state = build(date(2026, 11, 11), at('2026-11-11T09:45'), snap=old)
    assert 'gdp|2026Q1' not in state['periods'] and 'gdp|2026Q2' in state['periods']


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


def test_gdp_advance_shows_last_q3_value_and_other_estimates_none():
    # Production-shaped: gdp targets 2026-Q4 from Oct 1; the last Q3 value is from 2026-09-30.
    _, sept = build(date(2026, 9, 30), at('2026-09-30T17:00'), st=store(), rows=[],
                    res={'gdp': {'signals': [sig('gdp', '2026-Q3', 2.376, '2026-09-30')]}})
    q4 = {'gdp': {'signals': [sig('gdp', '2026-Q4', 1.9, '2026-10-26')]}}
    rows = [nq('GDP', '2026-10-29', '08:30', None, '3.9%', '3.8%')]
    advance = store(ev('gdp_advance', '2026Q3', '2026-10-29T08:30:00-04:00', 'bea'))
    view, state = build(date(2026, 10, 26), at('2026-10-26T17:00'), st=advance, rows=rows, res=q4, snap=sept)
    assert [(r['id'], r['nowcast'], r['consensus']) for r in view['rows']] == [('gdp_advance', '2.4%', '3.9%')]
    assert period(state, 'gdp', '2026-Q3')['value'] == 2.376 and period(state, 'gdp', '2026-Q4')['value'] == 1.9
    # Second estimate (2026-11-25): the Q3 value exists, but only the advance row carries a nowcast.
    rows = [nq('GDP', '2026-11-25', '08:30', None, '3.9%', '3.8%')]
    second = store(ev('gdp_second', '2026Q3', '2026-11-25T08:30:00-05:00', 'bea'))
    view, _ = build(date(2026, 11, 23), at('2026-11-23T09:45'), st=second, rows=rows, res=q4, snap=state)
    assert [(r['id'], r['label'], r['nowcast']) for r in view['rows']] == [('gdp_second', 'GDP, second est.', None)]
    view, _ = build(date(2026, 11, 23), at('2026-11-23T09:45'), st=store(), rows=rows, res=q4, snap=state)
    assert [(r['label'], r['unconfirmed'], r['nowcast']) for r in view['rows']] == [('GDP', True, None)]
    assert len(view['notices']) == 1 and view['notices'][0].startswith('BEA')


def test_payrolls_and_unemployment_show_last_october_values():
    # Production-shaped: labor targets switch to 2026-11 on Nov 1, before the Fri 11-06 jobs report.
    st = store(ev('empsit', '2026-10', '2026-11-06T08:30:00-05:00', 'bls_empsit'))
    october = {'labor': {'signals': [sig('labor_payrolls', '2026-10', 179.045, '2026-10-30'),
                                     sig('labor_unemployment', '2026-10', 4.1082, '2026-10-30')]}}
    _, state = build(date(2026, 10, 30), at('2026-10-30T17:00'), st=st, rows=[], res=october)
    november = {'labor': {'signals': [{'system': 'labor_payrolls', 'target_period': '2026-11', 'point_estimate': 150.0},
                                      {'system': 'labor_unemployment', 'target_period': '2026-11', 'point_estimate': 4.3}]}}
    view, state = build(date(2026, 11, 2), at('2026-11-02T17:00'), st=st, rows=[], res=november, snap=state)
    got = by_id(view)
    assert got['payrolls']['nowcast'] == '179K' and got['unemployment']['nowcast'] == '4.11%'
    assert got['payrolls']['day'] == 'Fri'
    view, _ = build(date(2026, 11, 6), at('2026-11-06T17:00'), st=st, rows=[], res=november, snap=state)
    assert by_id(view)['payrolls']['nowcast'] == '179K'     # after the print: kept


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


def test_new_week_resets_fomc_snapshot_but_keeps_period_values():
    old = {'schema_version': 2, 'week_of': '2026-11-02',
           'nowcasts': {'fomc': {'value': {'cut': 0, 'hold': 1, 'hike': 0}, 'captured_at': '2026-11-04T09:45:00-05:00'}},
           'periods': {'cpi_headline_mom|202610': {'system': 'cpi_headline_mom', 'target_period': '2026-10',
                                                     'value': 3.71, 'captured_at': '2026-10-30T17:00:00-04:00'}}}
    view, state = build(date(2026, 11, 11), at('2026-11-11T09:45'), snap=old)
    assert state['week_of'] == '2026-11-09' and state['schema_version'] == 2
    assert state['nowcasts'] == {}
    assert by_id(view)['cpi']['nowcast'] == '3.71%'
    assert period(state, 'cpi_headline_mom', '2026-10') == old['periods']['cpi_headline_mom|202610']


def test_nasdaq_non_clock_time_is_blank_not_an_error():
    rows = [nq('Initial Jobless Claims', '2026-11-12', 'Tentative', None, '194K', '191K'),
            nq('Michigan Consumer Sentiment', '2026-11-13', 'All Day', None, '50.5', '50.3'),
            nq('ISM Manufacturing PMI', '2026-11-10', '', None, '49.0', '48.7')]
    view, _ = build(date(2026, 11, 9), at('2026-11-09T09:45'), st=store(), rows=rows)
    got = by_id(view)
    assert {'claims', 'umich', 'ism_manufacturing'} <= set(got)     # CPI rows come from the inflation calendar
    assert all(got[k]['time'] is None for k in ('claims', 'umich', 'ism_manufacturing'))
    assert (got['claims']['day'], got['umich']['day']) == ('Thu', 'Fri')


def test_weekend_uses_the_week_just_ended_and_empty_week():
    view, state = build(date(2026, 11, 14), at('2026-11-14T09:45'))
    assert view['week_of'] == '2026-11-09' and state['week_of'] == '2026-11-09'
    view, _ = build(date(2026, 11, 30), at('2026-11-30T09:45'), st=store(), rows=[])
    assert view == {'week_of': '2026-11-30', 'rows': [], 'notices': []}


def test_snapshot_round_trip(tmp_path):
    path = tmp_path/'nested'/'weekly_releases_state.json'
    assert load_snapshot(path) is None
    state = {'schema_version': 2, 'week_of': '2026-11-09', 'nowcasts': {},
             'periods': {'cpi_headline_mom|202610': {'system': 'cpi_headline_mom', 'target_period': '2026-10',
                                                       'value': 3.2, 'captured_at': '2026-11-10T08:00:00-05:00'}}}
    save_snapshot(state, path)
    assert load_snapshot(path) == state
    assert not path.with_suffix('.json.tmp').exists()
    path.write_text('{broken')
    assert load_snapshot(path) is None
    path.write_text('{"schema_version": 3, "week_of": "2026-11-09", "nowcasts": {}, "periods": {}}')
    assert load_snapshot(path) is None
    assert SNAPSHOT_PATH.name == 'weekly_releases_state.json' and SNAPSHOT_PATH.parent.name == 'processed'


def test_schema_1_snapshot_migrates_keeping_fomc_only(tmp_path):
    path = tmp_path/'weekly_releases_state.json'
    fomc = {'value': {'cut': 0, 'hold': 1, 'hike': 0}, 'captured_at': '2026-12-08T09:45:00-05:00'}
    save_snapshot({'schema_version': 1, 'week_of': '2026-12-07',
                   'nowcasts': {'fomc': fomc, 'cpi': {'value': 3.2, 'captured_at': '2026-12-08T09:45:00-05:00'}}}, path)
    assert load_snapshot(path) == {'schema_version': 2, 'week_of': '2026-12-07', 'nowcasts': {'fomc': fomc},
                                   'periods': {}}


RETAIL_WEEK_STORE = store(ev('retail_sales', '2026-10', '2026-11-17T08:30:00-05:00', 'census'),
                          ev('indpro', '2026-10', '2026-11-17T09:15:00-05:00', 'g17'),
                          ev('housing_starts', '2026-10', '2026-11-18T08:30:00-05:00', 'census'))
OFFICIAL = {'RSAFS': {'2026-08-01': 700000.0, '2026-09-01': 705600.0, '2026-10-01': 707717.0},
            'INDPRO': {'2026-08-01': 100.0, '2026-09-01': 100.7},
            'HOUST': {'2026-09-01': 1307.0}}


def test_official_last_and_actual_fill_in_when_nasdaq_has_no_listings():
    """2026-11-16 live: Nasdaq had no listings Tue-Fri, so every value cell was blank."""
    err = 'Nasdaq had no listings for Tue Nov 17 to Fri Nov 20'
    view, _ = build(date(2026, 11, 17), at('2026-11-17T15:00'), st=RETAIL_WEEK_STORE, rows=[], err=err,
                    official_values=OFFICIAL)
    rows = by_id(view)
    assert (rows['retail_sales']['last'], rows['retail_sales']['actual']) == ('0.8%', '0.3%')
    assert (rows['indpro']['last'], rows['indpro']['actual']) == ('0.7%', None)       # out, not yet on FRED
    assert (rows['housing_starts']['last'], rows['housing_starts']['actual']) == ('1.307M', None)
    assert all(r['consensus'] is None and r['direction'] is None for r in rows.values())
    assert view['notices'] == [f'Weekly releases: {err}; consensus may be blank, and Nasdaq-dated rows '
                               '(claims, ISM, UMich) may be missing.']


def test_official_values_win_and_direction_uses_them():
    quotes = [nq('Retail Sales', '2026-11-17', '08:30', '0.4%', '0.2%', '0.9%'),
              nq('Housing Starts', '2026-11-18', '08:30', None, '1.320M', '1.310M')]
    view, _ = build(date(2026, 11, 17), at('2026-11-17T15:00'), st=RETAIL_WEEK_STORE, rows=quotes,
                    official_values=OFFICIAL)
    rows = by_id(view)
    assert (rows['retail_sales']['last'], rows['retail_sales']['consensus'], rows['retail_sales']['actual'],
            rows['retail_sales']['direction']) == ('0.8%', '0.2%', '0.3%', 'up')
    assert (rows['housing_starts']['last'], rows['housing_starts']['consensus']) == ('1.307M', '1.320M')
    assert rows['indpro']['last'] == '0.7%'
    assert view['notices'] == []


def test_without_official_data_nasdaq_values_stay():
    quotes = [nq('Retail Sales', '2026-11-17', '08:30', '0.4%', '0.2%', '0.9%')]
    view, _ = build(date(2026, 11, 17), at('2026-11-17T15:00'), st=RETAIL_WEEK_STORE, rows=quotes)
    row = by_id(view)['retail_sales']
    assert (row['last'], row['consensus'], row['actual'], row['direction']) == ('0.9%', '0.2%', '0.4%', 'up')


def test_claims_last_and_actual_come_from_fred_by_week_ending():
    quotes = [nq('Initial Jobless Claims', '2026-11-12', '08:30', '201K', '194K', '190K')]
    official = {'ICSA': {'2026-10-31': 191000.0, '2026-11-07': 200000.0}}
    view, _ = build(date(2026, 11, 12), at('2026-11-12T15:00'), rows=quotes, official_values=official)
    row = by_id(view)['claims']
    assert (row['last'], row['actual'], row['direction']) == ('191K', '200K', 'up')


def test_fred_failure_is_one_notice():
    view, _ = build(date(2026, 11, 17), at('2026-11-17T15:00'), st=RETAIL_WEEK_STORE, rows=[],
                    official_values={}, official_error='FRED unavailable for RSAFS (HTTP 500)')
    assert view['notices'] == ['Weekly releases: FRED unavailable for RSAFS (HTTP 500); '
                               'Last and Actual for those releases come from Nasdaq.']


def test_weekly_cpi_row_shows_release_to_release_mom():
    res = {'inflation': {'signals': [], 'release_signals': [
        {'system': 'cpi_headline_mom', 'target_period': '2026-10', 'point_estimate': 0.28},
        {'system': 'cpi_core_mom', 'target_period': '2026-10', 'point_estimate': 0.31}]},
        'labor': {'signals': []}, 'gdp': {'signals': []}}
    view, _ = build(date(2026, 11, 9), at('2026-11-09T14:19'), rows=CPI_WEEK_ROWS[:2], res=res)
    rows = by_id(view)
    assert rows['cpi']['nowcast'] == '0.28%' and rows['core_cpi']['nowcast'] == '0.31%'


def test_old_yoy_state_entries_are_ignored_not_fatal():
    old = {'schema_version': 2, 'week_of': '2026-11-09', 'nowcasts': {}, 'periods': {
        'inflation_headline|202611': {'system': 'inflation_headline', 'target_period': '2026-11',
                                      'value': 3.8, 'captured_at': '2026-11-09T14:00:00-05:00'}}}
    view, state = build(date(2026, 11, 9), at('2026-11-09T14:19'), rows=CPI_WEEK_ROWS[:2], snap=old)
    assert by_id(view)['cpi']['nowcast'] is None or by_id(view)['cpi']['nowcast'].endswith('%')
