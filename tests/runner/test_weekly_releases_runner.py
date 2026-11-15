"""Daily-run wiring for the release calendar and "This week's releases"."""
from datetime import date, datetime, timedelta
from pathlib import Path
import sys

import pandas as pd
import pytest

from runner import daily
import shared.release_calendar.nasdaq as nasdaq
import shared.release_calendar.store as store_mod
import shared.release_calendar.weekly as weekly

ROOT = Path(__file__).resolve().parents[2]
EMPTY = {'schema_version': 1, 'sources': {}}


@pytest.fixture
def calls(monkeypatch):
    """Record fetch_week / build_week_view / save_snapshot without network or disk writes."""
    seen = {'fetch_week': [], 'build': [], 'save': []}

    def fake_fetch(monday, *, fetch=True, **kw):
        seen['fetch_week'].append({'monday': monday, 'fetch': fetch})
        return [], None

    def fake_build(today, now, store, inflation_state, rows, error, release_list, results, snapshot,
                   *, fed_rates=None):
        seen['build'].append({'today': today, 'now': now, 'store': store, 'fed_rates': fed_rates})
        return {'week_of': '2026-11-09', 'rows': [], 'notices': []}, {'schema_version': 1}

    monkeypatch.setattr(nasdaq, 'fetch_week', fake_fetch)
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
    for p in ('release_calendar.json', 'release_calendar_receipts/', 'weekly_releases_state.json'):
        assert text.count(f'data/processed/{p}') >= 2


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
