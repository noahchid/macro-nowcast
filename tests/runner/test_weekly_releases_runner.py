"""Daily-run wiring for the release calendar and "This week's releases"."""
from datetime import date, datetime, timedelta
from pathlib import Path
import sys

import pandas as pd
import pytest

from runner import daily
import shared.release_calendar.nasdaq as nasdaq
import shared.release_calendar.official_values as official_values
import shared.release_calendar.store as store_mod
import shared.release_calendar.weekly as weekly

ROOT = Path(__file__).resolve().parents[2]
EMPTY = {'schema_version': 1, 'sources': {}}


@pytest.fixture(autouse=True)
def no_fred(monkeypatch):
    """No test here reaches FRED or writes its cache under data/processed."""
    monkeypatch.setattr(official_values, 'fetch_official', lambda *a, **k: ({}, None))


@pytest.fixture
def calls(monkeypatch):
    """Record fetch_week / fetch_official / build_week_view / save_snapshot without network or disk writes."""
    seen = {'fetch_week': [], 'fetch_official': [], 'build': [], 'save': []}

    def fake_fetch(monday, *, fetch=True, **kw):
        seen['fetch_week'].append({'monday': monday, 'fetch': fetch})
        return [], None

    def fake_official(release_list, *, fetch=True, today=None, **kw):
        seen['fetch_official'].append({'fetch': fetch, 'today': today, 'ids': [e['id'] for e in release_list]})
        return {'RSAFS': {'2026-10-01': 1.0}}, 'FRED unavailable for HOUST (HTTP 500)'

    def fake_build(today, now, store, inflation_state, rows, error, release_list, results, snapshot,
                   *, fed_rates=None, official_values=None, official_error=None):
        seen['build'].append({'today': today, 'now': now, 'store': store, 'fed_rates': fed_rates,
                              'official_values': official_values, 'official_error': official_error})
        return {'week_of': '2026-11-09', 'rows': [], 'notices': []}, {'schema_version': 1}

    monkeypatch.setattr(nasdaq, 'fetch_week', fake_fetch)
    monkeypatch.setattr(official_values, 'fetch_official', fake_official)
    monkeypatch.setattr(weekly, 'build_week_view', fake_build)
    monkeypatch.setattr(weekly, 'save_snapshot', lambda state, *a, **k: seen['save'].append(state))
    monkeypatch.setattr(weekly, 'load_snapshot', lambda *a, **k: None)
    return seen


def test_build_weekly_failure_never_raises(monkeypatch, calls):
    monkeypatch.setattr(weekly, 'build_week_view', lambda *a, **k: 1 / 0)
    results = {'fed': {'warnings': []}}
    assert daily._build_weekly(True, pd.Timestamp(date.today()), results, EMPTY) is None
    assert len(results['fed']['warnings']) == 1
    assert calls['save'] == []


def test_build_weekly_failure_without_fed_warns_in_calendar(monkeypatch, calls):
    monkeypatch.setattr(weekly, 'build_week_view', lambda *a, **k: 1 / 0)
    results = {}
    assert daily._build_weekly(False, pd.Timestamp(date.today()), results, EMPTY) is None
    assert len(results['calendar']['warnings']) == 1


def test_refresh_failure_never_raises(monkeypatch):
    monkeypatch.setattr(store_mod, 'refresh_store', lambda *a, **k: 1 / 0)
    monkeypatch.setattr(store_mod, 'load_store', lambda *a, **k: 1 / 0)
    store, warnings = daily._refresh_release_calendar(True)
    assert store == EMPTY and len(warnings) == 1


def test_refresh_passes_fetch_and_resets_fed_cache(monkeypatch):
    import fed.monitor as monitor
    seen = {}
    monkeypatch.setattr(store_mod, 'refresh_store', lambda *a, fetch=True, **k: (seen.setdefault('fetch', fetch), (EMPTY, ['w']))[1])
    monkeypatch.setattr(monitor, '_STORE_CACHE', {'stale': True})
    store, warnings = daily._refresh_release_calendar(False)
    assert seen['fetch'] is False and store == EMPTY and warnings == ['w']
    assert monitor._STORE_CACHE is None


def test_no_fetch_does_not_write_snapshot(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(weekly, 'SNAPSHOT_PATH', tmp_path/'state.json')
    view = daily._build_weekly(False, pd.Timestamp(date.today()), {}, EMPTY)
    assert view['week_of'] == '2026-11-09'
    assert calls['save'] == [] and calls['fetch_week'][0]['fetch'] is False
    assert not (tmp_path/'state.json').exists()


def test_fetch_today_saves_snapshot(calls):
    daily._build_weekly(True, pd.Timestamp(date.today()), {}, EMPTY)
    assert calls['save'] == [{'schema_version': 1}]
    assert calls['fetch_week'][0]['monday'] == date.today() - timedelta(days=date.today().weekday())


def test_replay_date_does_not_save_snapshot(calls):
    day = pd.Timestamp(date.today() - timedelta(days=30))
    daily._build_weekly(True, day, {}, EMPTY)
    assert calls['save'] == []
    build = calls['build'][0]
    assert build['today'] == day.date() and build['now'].date() == day.date()


def test_now_is_eastern_and_fed_rates_passed(monkeypatch, calls):
    import fed.live
    rates = pd.Series([3.75], index=pd.to_datetime(['2026-11-01']))
    monkeypatch.setattr(fed.live, 'load_series', lambda data_dir, day: ({'rate': rates}, {}, []))
    daily._build_weekly(False, pd.Timestamp(date.today()), {}, EMPTY)
    build = calls['build'][0]
    assert build['now'].utcoffset() is not None
    assert str(build['now'].tzinfo) == 'America/New_York'
    assert build['fed_rates'] is rates and build['store'] is EMPTY


def test_fed_rates_failure_leaves_none(monkeypatch, calls):
    import fed.live
    monkeypatch.setattr(fed.live, 'load_series', lambda *a: 1 / 0)
    assert daily._build_weekly(False, pd.Timestamp(date.today()), {}, EMPTY) is not None
    assert calls['build'][0]['fed_rates'] is None


def test_calendar_warnings_go_to_fed_else_calendar():
    results = {'fed': {'warnings': ['x']}}
    daily._attach_calendar_warnings(results, ['BLS calendar: stale.'])
    assert results['fed']['warnings'] == ['x', 'BLS calendar: stale.'] and 'calendar' not in results
    results = {}
    daily._attach_calendar_warnings(results, ['BLS calendar: stale.'])
    assert results == {'calendar': {'warnings': ['BLS calendar: stale.']}}
    results = {}
    daily._attach_calendar_warnings(results, [])
    assert results == {}


def test_archive_html_gets_weekly_view(monkeypatch):
    import runner.report as report
    seen = {}
    monkeypatch.setattr(report, 'render_dashboard', lambda *a, **k: seen.update(k) or '')
    report.build_html_report({}, {}, '2026-11-14', weekly_releases={'rows': []})
    assert seen['weekly_releases'] == {'rows': []}


def test_weekly_block_import_error_degrades(monkeypatch):
    from runner.email_render import render_dashboard
    monkeypatch.setitem(sys.modules, 'runner.email_weekly_releases', None)
    html = render_dashboard({}, {}, '2026-11-14', weekly_releases={'rows': [], 'notices': []})
    assert "This week's releases unavailable today" in html.replace('&#x27;', "'")


def test_workflow_force_adds_new_calendar_paths():
    text = (ROOT/'.github/workflows/daily.yml').read_text()
    # Both force-add blocks (restore over the cache, and the commit step) must carry every path.
    blocks = [step for step in text.split('\n      - name: ')
              if 'git add -f data/processed/inflation_release_calendar.json' in step]
    assert len(blocks) == 2
    for block in blocks:
        for p in ('release_calendar.json', 'release_calendar_receipts/', 'weekly_releases_state.json'):
            assert f'git add -f data/processed/{p}' in block, p


# --- Production-shaped signals through the real _build_weekly across two days ---

def _rs(system, target, value):
    return {'system': system, 'target_period': target, 'point_estimate': value}


def _signal(system, day, target, value):
    """A MacroSignal as signals/*.json holds it."""
    from shared.signal import MacroSignal
    return MacroSignal.from_dict({
        'schema_version': '1.0', 'system': system, 'date': day, 'target_period': target,
        'point_estimate': value, 'ci_lower': value - 0.5, 'ci_upper': value + 0.5,
        'probabilities': {'prob_gt_2.00': 0.99}, 'news': [], 'components': {}})


def _simulate_day(monkeypatch, stamp):
    now = datetime.fromisoformat(stamp).replace(tzinfo=daily.ET)

    class FakeDate(date):
        @classmethod
        def today(cls): return now.date()

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None): return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    monkeypatch.setattr(daily, 'date', FakeDate)
    monkeypatch.setattr(daily, 'datetime', FakeDatetime)
    return pd.Timestamp(now.date())


def test_build_weekly_shows_the_previous_weeks_value_for_the_released_month(tmp_path, monkeypatch):
    import fed.live
    import inflation.data.release_calendar as inflation_calendar
    path = tmp_path/'weekly_releases_state.json'
    load, save = weekly.load_snapshot, weekly.save_snapshot
    monkeypatch.setattr(weekly, 'load_snapshot', lambda *a, **k: load(path))
    monkeypatch.setattr(weekly, 'save_snapshot', lambda state, *a, **k: save(state, path))
    monkeypatch.setattr(inflation_calendar, 'load_state', lambda *a, **k: {'schema_version': 1, 'sources': {
        'cpi': {'events': {'2026-10': '2026-11-10T08:30:00-05:00'}}}})
    monkeypatch.setattr(fed.live, 'load_series', lambda data_dir, day: ({'rate': pd.Series(dtype=float)}, {}, []))
    cpi_rows = [{'name': 'CPI', 'et_date': '2026-11-10', 'time': '08:30', 'actual': None,
                 'consensus': '0.3%', 'previous': '0.6%'}]
    monkeypatch.setattr(nasdaq, 'fetch_week',
                        lambda monday, *, fetch=True, **kw: (cpi_rows if monday == date(2026, 11, 9) else [], None))

    # Day 1, Fri 2026-10-30: signals still target October.
    today = _simulate_day(monkeypatch, '2026-10-30T17:05')
    results = {'inflation': {'signals': [], 'release_signals': [_rs('cpi_headline_mom', '2026-10', 3.71),
                                         _rs('cpi_core_mom', '2026-10', 2.62)]}}
    daily._build_weekly(True, today, results, EMPTY)
    assert path.exists()

    # Day 2, Mon 2026-11-09 (CPI week): signals target November, October CPI prints Tuesday.
    today = _simulate_day(monkeypatch, '2026-11-09T14:19')
    results = {'inflation': {'signals': [], 'release_signals': [_rs('cpi_headline_mom', '2026-11', 3.86),
                                         _rs('cpi_core_mom', '2026-11', 2.71)]}}
    view = daily._build_weekly(True, today, results, EMPTY)
    rows = {r['id']: r for r in view['rows']}
    assert rows['cpi']['nowcast'] == '3.71%' and rows['core_cpi']['nowcast'] == '2.62%'
    assert rows['cpi']['consensus'] == '0.3%'
    state = load(path)
    assert state['week_of'] == '2026-11-09'
    assert state['periods']['cpi_headline_mom|202610']['value'] == 3.71
    assert state['periods']['cpi_headline_mom|202611']['value'] == 3.86


def test_main_refreshes_calendar_before_monitor_and_shares_the_weekly_view(tmp_path, monkeypatch):
    import types
    import fed.monitor as monitor
    import runner.email_render as email_render
    import runner.global_brief as global_brief
    import runner.operational_monitor as operational_monitor
    import runner.report as report
    order, seen = [], {}
    view = {'week_of': '2026-11-09', 'rows': [], 'notices': []}
    monkeypatch.setattr(daily, 'REPORTS_DIR', tmp_path/'reports')
    monkeypatch.setattr(daily, 'SIGNALS_DIR', tmp_path/'signals')
    for name in ('inflation.interface', 'labor.interface'):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(daily_nowcast=lambda **k: {'signals': []}))
    monkeypatch.setattr(daily, '_run_gdp', lambda *a: None)
    monkeypatch.setattr(store_mod, 'refresh_store',
                        lambda *a, fetch=True, **k: (order.append(('refresh', fetch)), (EMPTY, []))[1])
    monkeypatch.setattr(monitor, 'reset_store_cache', lambda: order.append('reset'))
    monkeypatch.setattr(monitor, 'build_monitor', lambda *a, **k: (order.append('monitor'), {'warnings': []})[1])
    monkeypatch.setattr(daily, '_build_weekly', lambda fetch, today, results, store: (order.append('weekly'), view)[1])
    monkeypatch.setattr(daily, '_build_desk', lambda fetch, today, results: order.append(('desk', fetch)))
    monkeypatch.setattr(operational_monitor, 'monitor_run', lambda *a, **k: None)
    monkeypatch.setattr(global_brief, 'load_brief', lambda: {'status': 'missing'})
    monkeypatch.setattr(report, 'build_text_report', lambda *a, **k: 'text')
    monkeypatch.setattr(report, 'build_html_report', lambda *a, **k: (seen.__setitem__('archive', k['weekly_releases']), '<html/>')[1])
    monkeypatch.setattr(email_render, 'render_dashboard', lambda *a, **k: (seen.__setitem__('email', k['weekly_releases']), '<html/>')[1])
    daily.main(fetch=False, run_date='2026-11-09')
    assert order == [('refresh', False), 'reset', 'monitor', 'weekly', ('desk', False)]
    assert seen['archive'] is view and seen['email'] is view


# --- Fed scoring and lookups follow the official calendar ---

def test_evaluate_scores_official_only_meetings(monkeypatch):
    import fed.monitor as monitor
    from fed.evaluate import evaluate
    seen = []
    monkeypatch.setattr(monitor, 'decision_days', lambda *a, **k: (date(2026, 5, 6),))
    monkeypatch.setattr(monitor, 'postmortem', lambda day, h, r: seen.append(day))
    evaluate([], pd.Series(dtype=float), date(2026, 11, 14))
    assert seen == [date(2026, 5, 13)]


def test_next_meeting_and_postmortem_pass_day_as_today(monkeypatch):
    import fed.monitor as monitor
    seen = []
    monkeypatch.setattr(monitor, 'decision_days', lambda store=None, today=None: seen.append(today) or ())
    monitor.next_meeting(date(2026, 3, 1))
    monitor.postmortem(date(2026, 4, 1), [], pd.Series(dtype=float))
    assert seen == [date(2026, 3, 1), date(2026, 4, 1)]


def test_official_values_fetched_with_the_run_fetch_flag_and_passed(calls):
    daily._build_weekly(False, pd.Timestamp(date.today()), {}, EMPTY)
    daily._build_weekly(True, pd.Timestamp(date.today()), {}, EMPTY)
    assert [c['fetch'] for c in calls['fetch_official']] == [False, True]
    assert calls['fetch_official'][0]['today'] == date.today() and 'retail_sales' in calls['fetch_official'][0]['ids']
    assert calls['build'][1]['official_values'] == {'RSAFS': {'2026-10-01': 1.0}}
    assert calls['build'][1]['official_error'] == 'FRED unavailable for HOUST (HTTP 500)'


def test_attach_release_nowcast_sets_signals_and_isolates_failures():
    from types import SimpleNamespace
    import runner.daily as daily
    res = SimpleNamespace(next_unpublished_month=pd.Timestamp('2026-11-01'),
                          forecast_path={'2026-11': {'headline': 3.5, 'core': 2.8, 'items': {}}})
    levels = {'CPIAUCSL': {'2025-11-01': 100.0, '2026-10-01': 103.0},
              'CPILFESL': {'2025-11-01': 200.0, '2026-10-01': 204.0}}
    results = {'inflation': {'result': res}}
    daily._attach_release_nowcast(results, levels)
    assert results['inflation']['release_nowcast']['reference'] == '2026-11'
    assert [s['system'] for s in results['inflation']['release_signals']] == ['cpi_headline_mom', 'cpi_core_mom']
    bad = {'inflation': {'result': object()}, 'fed': {}}
    daily._attach_release_nowcast(bad, None)          # no next_unpublished_month: nothing, no raise
    assert bad['inflation'].get('release_signals', []) == []
    boom = {'inflation': {'result': SimpleNamespace(next_unpublished_month='x', forecast_path=None)}, 'fed': {}}
    daily._attach_release_nowcast(boom, levels)
    assert 'Release-to-release CPI nowcast unavailable today' in boom['fed']['warnings']
