"""Release desk build orchestrator: synthetic inputs only, every fetcher monkeypatched (no network)."""
import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import desk.bls as bls
import desk.build as build
from desk.records import load_record, new_record, save_record

ET = ZoneInfo('America/New_York')
CPI_AT = datetime(2026, 12, 10, 8, 30, tzinfo=ET)
MEETING = date(2026, 12, 9)
FOMC_AT = datetime(2026, 12, 9, 14, 0, tzinfo=ET)
# Synthetic consensus values (never real Nasdaq figures); chosen so they are easy to spot in output.
CONS_HEADLINE, CONS_CORE = '0.47%', '0.31%'
NOWCAST = {'reference': '2026-11', 'headline_yoy': 2.9, 'core_yoy': 3.0, 'headline_mom': 0.22,
           'core_mom': 0.25, 'items_yoy': {'oer': 3.4, 'energy': 1.0}}
CATALOG = [
    {'code': 'SA0', 'name': 'All items', 'display_level': 0, 'parent': None, 'ancestors': [],
     'is_leaf': False, 'weight': 100.0},
    {'code': 'SA0L1E', 'name': 'All items less food and energy', 'display_level': 1, 'parent': 'SA0',
     'ancestors': ['SA0'], 'is_leaf': False, 'weight': 80.0},
    {'code': 'SEHC', 'name': "Owners' equivalent rent", 'display_level': 2, 'parent': 'SA0L1E',
     'ancestors': ['SA0L1E', 'SA0'], 'is_leaf': True, 'weight': 26.0},
    {'code': 'SEEE04', 'name': 'Smartphones', 'display_level': 2, 'parent': 'SA0L1E',
     'ancestors': ['SA0L1E', 'SA0'], 'is_leaf': True, 'weight': 0.3},
]
VIEW = {'available': True, 'probabilities': {'cut': 0.2, 'hold': 0.7, 'hike': 0.1}, 'call': 'hold'}
FED_PRE = {'generated_at': '2026-12-08T10:00:00-05:00', 'as_of': '2026-12-08', 'meeting_date': '2026-12-09',
           'eligible_for_review': True, 'postmortem': None,
           'views': {'observed': dict(VIEW, label='Observed', provenance={'cpi': {'period': '2026-10-01'}}),
                     'nowcast': dict(VIEW, label='Nowcast'),
                     'market': dict(VIEW, label='Market', market_as_of='2026-12-07', expected_bps=-5.0)}}
FED_POST = {'generated_at': '2026-12-10T10:00:00-05:00', 'as_of': '2026-12-10', 'meeting_date': '2027-01-27',
            'eligible_for_review': True, 'views': FED_PRE['views'],
            'postmortem': {'meeting_date': '2026-12-09', 'status': 'scored', 'actual': 'hold', 'actual_bps': 0,
                           'actual_date': '2026-12-10', 'views': {}}}


def _series(end: str, n: int = 90) -> pd.Series:
    idx = pd.date_range(end=pd.Timestamp(f'{end}-01'), periods=n, freq='MS')
    k = np.arange(n)
    return pd.Series(100 * 1.002 ** k * (1 + 0.002 * np.sin(k * 1.7)), index=idx)


@pytest.fixture
def env(tmp_path, monkeypatch):
    import fed.live
    import fed.monitor
    import inflation.data.release_calendar as release_calendar
    import shared.release_calendar.nasdaq as nasdaq
    import shared.release_calendar.official_values as official_values

    state = SimpleNamespace(bls_calls=[], catalog_calls=[], week_calls=[], official_calls=[], bls_end='2026-11',
                            cpi_actual=None, fomc_actual='3.50%', fed=[FED_PRE],
                            root=tmp_path / 'desk', site=tmp_path / 'site', data=tmp_path / 'data')
    state.data.mkdir()

    def fake_fetch_series(ids, *, start_year, end_year, get=None, cache_dir=None, max_age=None, **kw):
        state.bls_calls.append({'ids': list(ids), 'start': start_year, 'end': end_year, 'get': get,
                                'cache_dir': cache_dir, 'max_age': max_age})
        if get is not None:
            get(bls.API_URL, {})          # the offline getter must refuse instead of touching the network
        return {sid: _series(state.bls_end) for sid in ids if sid != 'CUSR0000SEEE04'}

    def fake_fetch_series_default(ids, *, start_year, end_year, get=None, cache_dir=None,
                                  max_age=timedelta(hours=6), **kw):
        return fake_fetch_series(ids, start_year=start_year, end_year=end_year, get=get,
                                 cache_dir=cache_dir, max_age=max_age)

    def fake_catalog(*, get=None, cache_dir=None, year=None):
        state.catalog_calls.append({'get': get, 'cache_dir': cache_dir, 'year': year})
        return [dict(c) for c in CATALOG]   # as if served from the 90-day cache

    def fake_week(monday, *, fetch=True, cache_dir=None, **kw):
        state.week_calls.append({'monday': monday, 'fetch': fetch, 'cache_dir': cache_dir})
        return [{'name': 'CPI', 'et_date': '2026-12-10', 'time': '08:30', 'actual': state.cpi_actual,
                 'consensus': CONS_HEADLINE, 'previous': '0.2%'},
                {'name': 'Core CPI', 'et_date': '2026-12-10', 'time': '08:30', 'actual': None,
                 'consensus': CONS_CORE, 'previous': '0.2%'},
                {'name': 'Fed Interest Rate Decision', 'et_date': '2026-12-09', 'time': '14:00',
                 'actual': state.fomc_actual, 'consensus': '3.50%', 'previous': '3.75%'}], None

    def fake_official(release_list, *, fetch=True, today=None, cache_path=None, **kw):
        state.official_calls.append({'ids': [e['id'] for e in release_list], 'fetch': fetch,
                                     'cache_path': cache_path})
        return {'CPIAUCSL': {'2025-11-01': 300.0, '2026-10-01': 308.0, '2026-11-01': 309.0},
                'CPILFESL': {'2025-11-01': 320.0, '2026-10-01': 329.0, '2026-11-01': 330.0}}, None

    monkeypatch.setattr(bls, 'fetch_series', fake_fetch_series_default)
    monkeypatch.setattr(bls, 'load_catalog', fake_catalog)
    monkeypatch.setattr(nasdaq, 'fetch_week', fake_week)
    monkeypatch.setattr(official_values, 'fetch_official', fake_official)
    monkeypatch.setattr(release_calendar, 'load_state', lambda *a, **k: {'schema_version': 1, 'sources': {
        'cpi': {'events': {'2026-10': '2026-11-10T08:30:00-05:00', '2026-11': '2026-12-10T08:30:00-05:00',
                           '2026-12': '2027-01-13T08:30:00-05:00'}}}})
    monkeypatch.setattr(fed.monitor, 'decision_days',
                        lambda store=None, today=None: (date(2026, 10, 28), MEETING, date(2027, 1, 27)))
    monkeypatch.setattr(fed.live, 'load_series', lambda data_dir, day: (
        {'rate': pd.Series([3.75, 3.75], index=pd.to_datetime(['2026-11-30', '2026-12-08']))}, {}, []))

    def run(now, **kw):
        (state.data / 'fed_decision_history.json').write_text(json.dumps(state.fed))
        args = dict(results=None, release_nowcast=NOWCAST, fetch=True, save=True,
                    root=state.root, site_dir=state.site, data_dir=state.data) | kw
        return build.build_desk(now, **args)

    state.run = run
    return state


def test_end_to_end_writes_cpi_and_fomc_records_and_site(env):
    morning = datetime(2026, 12, 9, 10, 0, tzinfo=ET)
    assert env.run(morning) == []
    cpi = load_record('cpi', 'cpi-2026-11', env.root)
    fomc = load_record('fomc', 'fomc-2026-12-09', env.root)
    assert cpi['preview']['scoreboard']['headline']['mom']['consensus'] == pytest.approx(0.47)
    assert cpi['preview']['scoreboard']['core']['mom']['ours'] == pytest.approx(0.25)
    assert len(cpi['preview_history']) == 1 and cpi['review'] is None
    assert fomc['preview']['current_range'] == '3.50–3.75%'
    assert fomc['preview']['views']['observed']['call'] == 'hold'
    assert fomc['review'] is None

    evening = datetime(2026, 12, 9, 18, 0, tzinfo=ET)
    assert env.run(evening) == []
    fomc = load_record('fomc', 'fomc-2026-12-09', env.root)
    assert fomc['preview']['as_of'] == morning.isoformat()          # frozen at the decision
    assert fomc['review']['decision'] == '3.50%' and fomc['review']['pending'] == ['scores']
    names = {p.name for p in env.site.iterdir()}
    assert {'index.html', 'archive.html', 'style.css', 'cpi-2026-11.html', 'fomc-2026-12-09.html'} <= names


def test_cpi_review_on_release_day_refetches_bls_with_nsa_fallback(env):
    env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET))
    rec = load_record('cpi', 'cpi-2026-11', env.root)
    review = rec['review']
    assert review['scoreboard']['headline']['mom']['actual'] == pytest.approx((309 / 308 - 1) * 100)
    assert review['scoreboard']['headline']['mom']['consensus'] == pytest.approx(0.47)
    assert review['fixed_lines'] is not None and 'fixed_lines' not in review['pending']
    full = [c for c in env.bls_calls if 'CUSR0000SEHC' in c['ids'] and len(c['ids']) == len(CATALOG)]
    assert len(full) == 1
    assert full[0]['max_age'] == timedelta(0)                       # release day: never the 6h cache
    assert (full[0]['start'], full[0]['end']) == (2020, 2026)
    nsa = [c for c in env.bls_calls if any(i.startswith('CUUR') for i in c['ids'])]
    assert len(nsa) == 1 and nsa[0]['ids'] == ['CUUR0000SEEE04'] and nsa[0]['max_age'] == timedelta(0)
    assert all(c['cache_dir'] == env.data / 'bls_cpi' for c in env.bls_calls + env.catalog_calls)
    assert env.catalog_calls[0]['year'] == 2025 and env.catalog_calls[0]['get'] is None
    assert env.official_calls and set(env.official_calls[0]['ids']) == {'cpi', 'core_cpi'}
    assert env.official_calls[0]['cache_path'] == env.data / 'weekly_releases_fred.json'
    assert rec['preview'] is None                                    # no pre-release run: never back-filled


def test_cpi_review_after_release_day_uses_default_cache_age(env):
    env.run(datetime(2026, 12, 11, 10, 0, tzinfo=ET))
    assert env.bls_calls and all(c['max_age'] == timedelta(hours=6) for c in env.bls_calls)


def test_review_waits_for_the_reference_month_in_bls(env):
    env.bls_end = '2026-10'                                          # BLS has not posted November yet
    env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET))
    review = load_record('cpi', 'cpi-2026-11', env.root)['review']
    assert review['fixed_lines'] is None
    assert {'fixed_lines', 'unusual', 'watchlist'} <= set(review['pending'])


def test_bls_outage_marks_detail_pending_with_one_notice(env, monkeypatch):
    def down(*a, **k):
        raise bls.BLSError('down')
    monkeypatch.setattr(bls, 'fetch_series', down)
    notices = env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET))
    assert notices == ['Release desk: BLS data unavailable']
    review = load_record('cpi', 'cpi-2026-11', env.root)['review']
    assert review['scoreboard']['headline']['mom']['actual'] is not None
    assert 'fixed_lines' in review['pending']


def test_closed_review_is_not_rebuilt(env):
    env.fed = [FED_PRE, FED_POST]
    rec = new_record('cpi', 'cpi-2026-11', 'CPI · November 2026', '2026-11', CPI_AT)
    rec['review'] = {'pending': [], 'updated_at': '2026-12-10T10:00:00-05:00'}
    save_record(rec, env.root)
    env.run(datetime(2026, 12, 11, 10, 0, tzinfo=ET))
    assert env.bls_calls == [] and env.official_calls == []
    assert load_record('cpi', 'cpi-2026-11', env.root)['review'] == rec['review']
    fomc = load_record('fomc', 'fomc-2026-12-09', env.root)['review']
    assert fomc['pending'] == [] and fomc['postmortem']['status'] == 'scored'


def test_save_false_writes_no_records_but_renders(env):
    env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET), save=False)
    assert not env.root.exists() or not list(env.root.rglob('*.json'))
    assert (env.site / 'cpi-2026-11.html').exists() and (env.site / 'fomc-2026-12-09.html').exists()


def test_kind_raising_gives_one_notice_and_other_kind_builds(env, monkeypatch):
    import desk.kinds.cpi as cpi
    monkeypatch.setattr(cpi, 'build_preview', lambda *a, **k: 1 / 0)
    notices = env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET))
    assert notices == ['Release desk: CPI preview unavailable']
    assert load_record('fomc', 'fomc-2026-12-09', env.root)['preview'] is not None
    assert load_record('cpi', 'cpi-2026-11', env.root) is None     # the failed stage's new empty record is not saved


def test_failed_stage_prints_one_value_free_line(env, monkeypatch, capsys):
    import desk.kinds.cpi as cpi

    def boom(*a, **k):
        raise RuntimeError('consensus 0.47 broke')
    monkeypatch.setattr(cpi, 'build_preview', boom)
    env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET))
    out = capsys.readouterr().out
    assert out == '[desk] CPI preview failed: RuntimeError\n[desk] 2 events, 1 saved, 1 notices\n'


def test_replay_skips_previews_and_rendering(env, monkeypatch):
    import desk.kinds.cpi as cpi
    import desk.kinds.fomc as fomc
    import desk.render as render
    monkeypatch.setattr(cpi, 'build_preview', lambda *a, **k: pytest.fail('replay must not build a preview'))
    monkeypatch.setattr(fomc, 'build_preview', lambda *a, **k: pytest.fail('replay must not build a preview'))
    monkeypatch.setattr(render, 'render_site', lambda *a, **k: pytest.fail('replay must not render'))
    assert env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET), save=False, replay=True) == []
    assert not env.site.exists()


def test_live_review_without_a_preview_uses_labelled_month_end_ours(env):
    pd.DataFrame([['2026-11-27', '2026-11-01', 3.2, 2.7], ['2026-12-11', '2026-11-01', 9.9, 9.9]],
                 columns=['date', 'target_month', 'headline', 'core']).to_csv(
        env.data / build.MONTH_END_HISTORY, index=False)
    env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET))     # first run after the print: no preview was frozen
    rec = load_record('cpi', 'cpi-2026-11', env.root)
    assert rec['preview'] is None and rec['ours_basis'] == 'month-end'
    board = rec['review']['scoreboard']
    assert board['headline']['yoy']['ours'] == pytest.approx(3.2) and board['core']['yoy']['ours'] == pytest.approx(2.7)
    assert board['headline']['mom']['ours'] is None


def test_kind_import_error_is_a_notice(env, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'desk.kinds.cpi', None)
    notices = env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET))
    assert notices == ['Release desk: CPI preview unavailable', 'Release desk: CPI review unavailable']
    assert load_record('fomc', 'fomc-2026-12-09', env.root)['review'] is not None


def test_printed_output_is_counts_only(env, capsys):
    env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET))
    out = capsys.readouterr()
    assert out.out == '[desk] 2 events, 2 saved, 0 notices\n' and out.err == ''
    for value in ('0.47', '0.31', '3.50', '0.22', '0.25'):
        assert value not in out.out


def test_unchanged_records_are_not_resaved(env, capsys):
    env.fed = [FED_PRE, FED_POST]
    env.run(datetime(2026, 12, 11, 10, 0, tzinfo=ET))
    capsys.readouterr()
    env.run(datetime(2026, 12, 11, 11, 0, tzinfo=ET))
    assert capsys.readouterr().out == '[desk] 2 events, 1 saved, 0 notices\n'   # CPI review still pending fed


def test_unreadable_record_is_never_overwritten(env):
    path = env.root / 'cpi' / 'cpi-2026-11.json'
    path.parent.mkdir(parents=True)
    path.write_text('{not json')
    notices = env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET))
    assert path.read_text() == '{not json'
    assert notices == ['Release desk: CPI record unreadable; left unchanged']
    assert load_record('fomc', 'fomc-2026-12-09', env.root) is not None


def test_preview_history_passed_to_build_preview_excludes_today(env, monkeypatch):
    import desk.kinds.cpi as cpi
    real, seen = cpi.build_preview, []
    monkeypatch.setattr(cpi, 'build_preview', lambda *a: (seen.append(a[-1]), real(*a))[1])
    env.run(datetime(2026, 12, 8, 10, 0, tzinfo=ET))
    env.run(datetime(2026, 12, 9, 9, 0, tzinfo=ET))
    env.run(datetime(2026, 12, 9, 11, 0, tzinfo=ET))
    assert [len(h) for h in seen] == [0, 1, 1]
    assert all(h[0]['as_of'].startswith('2026-12-08') for h in seen[1:])
    rec = load_record('cpi', 'cpi-2026-11', env.root)
    assert [h['as_of'][:10] for h in rec['preview_history']] == ['2026-12-08', '2026-12-09']
    assert len(rec['preview']['path']['points']) == 2


def test_preview_without_a_matching_nowcast_is_a_notice(env):
    notices = env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET), release_nowcast=dict(NOWCAST, reference='2026-12'))
    assert notices == ['Release desk: CPI preview unavailable']
    assert load_record('cpi', 'cpi-2026-11', env.root) is None


def test_release_nowcast_falls_back_to_results(env):
    results = {'inflation': {'release_nowcast': NOWCAST}}
    assert env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET), release_nowcast=None, results=results) == []
    assert load_record('cpi', 'cpi-2026-11', env.root)['preview'] is not None


def test_no_fetch_never_reaches_the_network(env):
    notices = env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET), fetch=False, save=False)
    assert notices == []                          # missing offline cache is not an outage
    assert env.bls_calls and all(c['get'] is not None for c in env.bls_calls + env.catalog_calls)
    assert all(not c['fetch'] for c in env.week_calls + env.official_calls)


def test_render_failure_is_one_notice(env, monkeypatch):
    import desk.render as render
    monkeypatch.setattr(render, 'render_site', lambda *a, **k: 1 / 0)
    notices = env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET))
    assert notices == ['Release desk: site render unavailable']
    assert load_record('cpi', 'cpi-2026-11', env.root) is not None


def test_site_includes_saved_records_outside_the_window(env):
    old = new_record('cpi', 'cpi-2026-06', 'CPI · June 2026', '2026-06', datetime(2026, 7, 14, 8, 30, tzinfo=ET))
    save_record(old, env.root)
    env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET))
    assert (env.site / 'cpi-2026-06.html').exists()


def test_evening_mode_builds_fomc_review_only_with_fresh_nasdaq(env):
    notices = env.run(datetime(2026, 12, 9, 18, 0, tzinfo=ET), mode='evening', release_nowcast=None)
    assert notices == []
    assert env.bls_calls == [] and env.official_calls == []
    assert load_record('cpi', 'cpi-2026-11', env.root) is None
    assert load_record('fomc', 'fomc-2026-12-09', env.root)['review']['decision'] == '3.50%'
    # The morning run cached today's listing without the 2pm decision; the evening reads Nasdaq afresh.
    assert env.week_calls and all(c['cache_dir'] != env.data / 'nasdaq_calendar' for c in env.week_calls)
    assert all(c['fetch'] for c in env.week_calls)


def test_daily_mode_reads_the_shared_nasdaq_cache(env):
    env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET))
    assert env.week_calls and all(c['cache_dir'] == env.data / 'nasdaq_calendar' for c in env.week_calls)
    assert {c['monday'] for c in env.week_calls} == {date(2026, 12, 7)}


def test_unknown_mode_is_rejected(env):
    with pytest.raises(ValueError):
        env.run(datetime(2026, 12, 9, 10, 0, tzinfo=ET), mode='weekly')


def test_cli_no_fetch_does_not_save(monkeypatch, tmp_path):
    monkeypatch.setattr(build, 'ROOT', tmp_path)                 # no .env
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    seen = {}
    monkeypatch.setattr(build, 'build_desk', lambda now, **kw: seen.update(kw, now=now) or [])
    assert build.main(['--no-fetch']) == 0
    assert seen['fetch'] is False and seen['save'] is False and seen['mode'] == 'daily'
    assert build.main(['--evening']) == 0
    assert seen['fetch'] is True and seen['save'] is True and seen['mode'] == 'evening'
    assert seen['now'].tzinfo is not None


def test_cli_saves_only_in_ci_or_with_save_flag(monkeypatch, tmp_path):
    monkeypatch.setattr(build, 'ROOT', tmp_path)
    monkeypatch.delenv('GITHUB_ACTIONS', raising=False)
    seen = {}
    monkeypatch.setattr(build, 'build_desk', lambda now, **kw: seen.update(kw) or [])
    assert build.main([]) == 0 and seen['fetch'] is True and seen['save'] is False
    assert build.main(['--evening']) == 0 and seen['save'] is False
    assert build.main(['--save']) == 0 and seen['save'] is True
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    assert build.main([]) == 0 and seen['save'] is True


def test_local_cli_build_writes_no_records(env, monkeypatch, tmp_path):
    monkeypatch.setattr(build, 'ROOT', tmp_path)
    monkeypatch.delenv('GITHUB_ACTIONS', raising=False)
    real = build.build_desk
    monkeypatch.setattr(build, 'build_desk', lambda now, **kw: real(
        datetime(2026, 12, 9, 10, 0, tzinfo=ET), **(kw | {'release_nowcast': NOWCAST, 'root': env.root,
                                                          'site_dir': env.site, 'data_dir': env.data})))
    (env.data / 'fed_decision_history.json').write_text(json.dumps(env.fed))
    assert build.main([]) == 0
    assert not env.root.exists() or not list(env.root.rglob('*.json'))
    assert (env.site / 'cpi-2026-11.html').exists()


def test_bls_outage_after_release_day_keeps_filled_detail(env, monkeypatch):
    env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET))
    first = load_record('cpi', 'cpi-2026-11', env.root)['review']
    assert first['fixed_lines'] is not None and first['pending'] == ['fed']   # still open, waiting on fed

    def down(*a, **k):
        raise bls.BLSError('down')
    monkeypatch.setattr(bls, 'fetch_series', down)
    assert env.run(datetime(2026, 12, 11, 10, 0, tzinfo=ET)) == ['Release desk: BLS data unavailable']
    review = load_record('cpi', 'cpi-2026-11', env.root)['review']
    assert review['updated_at'].startswith('2026-12-11')                     # rebuilt, not skipped
    for section in ('fixed_lines', 'unusual', 'watchlist'):
        assert review[section] == first[section]
    assert review['pending'] == ['fed']


def test_carry_forward_never_resurrects_a_section_still_pending_before():
    old = {'fixed_lines': None, 'scoreboard': {'x': 1}, 'pending': ['fixed_lines', 'fed']}
    new = {'fixed_lines': None, 'scoreboard': None, 'fed': {}, 'pending': ['scoreboard', 'fixed_lines', 'fed']}
    out = build._carry_forward(old, new)
    assert out['scoreboard'] == {'x': 1} and out['pending'] == ['fixed_lines', 'fed']
    assert build._carry_forward(None, new) is new


def test_fomc_decision_survives_a_missing_nasdaq_read(env):
    env.run(datetime(2026, 12, 9, 18, 0, tzinfo=ET), mode='evening')
    assert load_record('fomc', 'fomc-2026-12-09', env.root)['review']['decision'] == '3.50%'
    env.fomc_actual = None                                   # next morning: Nasdaq listing without the actual
    env.run(datetime(2026, 12, 10, 7, 0, tzinfo=ET))
    review = load_record('fomc', 'fomc-2026-12-09', env.root)['review']
    assert review['decision'] == '3.50%' and review['pending'] == ['scores']
    env.fed = [FED_PRE, FED_POST]                            # postmortem arrives; Nasdaq still missing
    env.run(datetime(2026, 12, 10, 10, 0, tzinfo=ET))
    review = load_record('fomc', 'fomc-2026-12-09', env.root)['review']
    assert review['decision'] == '3.50%'                     # not replaced by the postmortem's bp string
    assert review['pending'] == [] and review['postmortem']['status'] == 'scored'
