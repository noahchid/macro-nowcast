"""Daily-run wiring for the release desk: never raises, saves only on a fetching run for today."""
import sys
import types
from datetime import date, timedelta

import pandas as pd

import desk.build as desk_build
from runner import daily

EMPTY = {'schema_version': 1, 'sources': {}}


def test_build_desk_failure_never_raises_and_is_one_notice(monkeypatch, capsys):
    monkeypatch.setattr(desk_build, 'build_desk', lambda *a, **k: 1 / 0)
    results = {'fed': {'warnings': []}}
    daily._build_desk(True, pd.Timestamp(date.today()), results)
    assert results['fed']['warnings'] == ['Release desk unavailable today']
    assert 'ZeroDivisionError' in capsys.readouterr().out


def test_build_desk_import_failure_is_one_notice(monkeypatch):
    monkeypatch.setitem(sys.modules, 'desk.build', None)
    results = {}
    daily._build_desk(False, pd.Timestamp(date.today()), results)
    assert results == {'calendar': {'warnings': ['Release desk unavailable today']}}


def test_build_desk_passes_notices_nowcast_and_save_flag(monkeypatch):
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    seen = []
    monkeypatch.setattr(desk_build, 'build_desk',
                        lambda now, **kw: (seen.append(dict(kw, now=now)), ['Release desk: CPI review unavailable'])[1])
    nowcast = {'reference': '2026-11'}
    results = {'fed': {'warnings': ['x']}, 'inflation': {'release_nowcast': nowcast}}
    today = pd.Timestamp(date.today())
    daily._build_desk(True, today, results)
    daily._build_desk(False, today, results)
    daily._build_desk(True, pd.Timestamp(date.today() - timedelta(days=30)), results)
    assert [s['save'] for s in seen] == [True, False, False]
    assert [s['fetch'] for s in seen] == [True, False, True]
    assert [s['replay'] for s in seen] == [False, False, True]     # a past date: no previews, no render
    assert all(s['release_nowcast'] is nowcast and s['results'] is results for s in seen)
    assert str(seen[0]['now'].tzinfo) == 'America/New_York'
    assert seen[2]['now'].date() == date.today() - timedelta(days=30)
    assert results['fed']['warnings'] == ['x'] + ['Release desk: CPI review unavailable'] * 3


def test_build_desk_without_inflation_result(monkeypatch):
    seen = {}
    monkeypatch.setattr(desk_build, 'build_desk', lambda now, **kw: seen.update(kw) or [])
    results = {}
    daily._build_desk(True, pd.Timestamp(date.today()), results)
    assert seen['release_nowcast'] is None and results == {}


def test_desk_failure_still_renders_the_email_with_the_notice(tmp_path, monkeypatch):
    """Degraded run: the desk raising leaves the combined report and the email intact."""
    import fed.monitor as monitor
    import runner.global_brief as global_brief
    import runner.operational_monitor as operational_monitor
    import shared.release_calendar.store as store_mod
    monkeypatch.setattr(daily, 'REPORTS_DIR', tmp_path / 'reports')
    monkeypatch.setattr(daily, 'SIGNALS_DIR', tmp_path / 'signals')
    def failed(**kwargs):
        raise RuntimeError('system down')
    for name in ('inflation.interface', 'labor.interface'):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(daily_nowcast=failed))
    monkeypatch.setattr(daily, '_run_gdp', lambda *a: None)
    monkeypatch.setattr(daily, '_run_gdp_nowcast', lambda *a: None)
    monkeypatch.setattr(store_mod, 'refresh_store', lambda *a, **k: (EMPTY, []))
    monkeypatch.setattr(monitor, 'build_monitor', lambda *a, **k: 1 / 0)
    monkeypatch.setattr(daily, '_build_weekly', lambda *a: None)
    monkeypatch.setattr(operational_monitor, 'monitor_run', lambda *a, **k: None)
    monkeypatch.setattr(global_brief, 'load_brief', lambda: {'status': 'missing'})

    def boom(*a, **k):
        raise RuntimeError('desk exploded')
    monkeypatch.setattr(desk_build, 'build_desk', boom)

    out = daily.main(fetch=False, run_date='2026-12-10')
    assert set(out['errors']) == {'inflation', 'labor', 'fed'}   # the desk is not a system failure
    email = (tmp_path / 'reports' / '2026-12-10_macro_nowcast_email.html').read_text()
    assert 'Release desk unavailable today' in email
    assert 'desk exploded' not in email
    assert out['html_path'].exists() and out['text_path'].exists()


def test_build_desk_saves_only_in_ci(monkeypatch):
    """A local fetching run for today must not save: a later private-data push would revert CI's records."""
    monkeypatch.delenv('GITHUB_ACTIONS', raising=False)
    seen = {}
    monkeypatch.setattr(desk_build, 'build_desk', lambda now, **kw: seen.update(kw) or [])
    daily._build_desk(True, pd.Timestamp(date.today()), {})
    assert seen['fetch'] is True and seen['save'] is False
