"""Release desk launch backfill: synthetic inputs only, every fetcher monkeypatched (no network)."""
import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import desk.bls as bls
import desk.build as build
from desk.records import load_all, load_record, new_record, save_record
from desk.render import render_site

ET = ZoneInfo('America/New_York')
NOW = datetime(2026, 12, 10, 12, 0, tzinfo=ET)          # after the November CPI print
# Synthetic consensus value (never a real Nasdaq figure).
CONS_HEADLINE = '0.47%'
CATALOG = [
    {'code': 'SA0', 'name': 'All items', 'display_level': 0, 'parent': None, 'ancestors': [],
     'is_leaf': False, 'weight': 100.0},
    {'code': 'SA0L1E', 'name': 'All items less food and energy', 'display_level': 1, 'parent': 'SA0',
     'ancestors': ['SA0'], 'is_leaf': False, 'weight': 80.0},
    {'code': 'SEHC', 'name': "Owners' equivalent rent", 'display_level': 2, 'parent': 'SA0L1E',
     'ancestors': ['SA0L1E', 'SA0'], 'is_leaf': True, 'weight': 26.0},
]
CPI_EVENTS = {'2026-09': '2026-10-14T08:30:00-04:00', '2026-10': '2026-11-10T08:30:00-05:00',
              '2026-11': '2026-12-10T08:30:00-05:00', '2026-12': '2027-01-13T08:30:00-05:00'}
MEETINGS = (date(2026, 9, 16), date(2026, 10, 28), date(2026, 12, 9), date(2027, 1, 27))
PM = {'status': 'scored', 'actual': 'cut', 'actual_bps': -25, 'actual_date': '2026-10-29', 'views': {}}
FED = [{'generated_at': '2026-10-29T10:00:00-04:00', 'meeting_date': '2026-12-09', 'eligible_for_review': True,
        'views': {}, 'postmortem': dict(PM, meeting_date='2026-10-28')},
       {'generated_at': '2026-12-10T10:00:00-05:00', 'meeting_date': '2027-01-27', 'eligible_for_review': True,
        'views': {}, 'postmortem': dict(PM, meeting_date='2026-12-09', actual='hold', actual_bps=0)}]
HISTORY_COLUMNS = ['date', 'target_month', 'headline', 'core', 'headline_lower', 'headline_upper', 'oer_fc',
                   'asof', 'next_unpublished_month', 'forecast_path']
HISTORY = [  # month-end rows exist for November only: October must stay missing, never reconstructed
    ['2026-11-26', '2026-11-01 00:00:00', 3.10, 2.60, 2.5, 3.7, 3.3, '', '2026-11-01 00:00:00', ''],
    ['2026-11-27', '2026-11-01 00:00:00', 3.20, 2.70, 2.6, 3.8, 3.3, '', '2026-11-01 00:00:00', ''],
    ['2026-12-07', '2026-12-01 00:00:00', 3.50, 2.80, 2.9, 4.1, 3.3, '', '2026-11-01 00:00:00', ''],
]


def _series(end: str, n: int = 90) -> pd.Series:
    idx = pd.date_range(end=pd.Timestamp(f'{end}-01'), periods=n, freq='MS')
    k = np.arange(n)
    return pd.Series(100 * 1.002 ** k * (1 + 0.002 * np.sin(k * 1.7)), index=idx)


def _levels(base: float) -> dict:
    months = pd.period_range('2025-08', '2026-11', freq='M')
    return {f'{p}-01': base + i for i, p in enumerate(months)}


@pytest.fixture
def env(tmp_path, monkeypatch):
    import fed.live
    import fed.monitor
    import inflation.data.release_calendar as release_calendar
    import shared.release_calendar.nasdaq as nasdaq
    import shared.release_calendar.official_values as official_values

    state = SimpleNamespace(week_calls=[], bls_calls=[], events=dict(CPI_EVENTS), meetings=MEETINGS, fed=FED,
                            nasdaq_rows=[], root=tmp_path / 'desk', site=tmp_path / 'site', data=tmp_path / 'data')
    state.data.mkdir()
    pd.DataFrame(HISTORY, columns=HISTORY_COLUMNS).to_csv(
        state.data / 'inflation_daily_nowcast_history.csv', index=False)

    def fake_fetch_series(ids, *, start_year, end_year, get=None, cache_dir=None, max_age=None, **kw):
        state.bls_calls.append({'ids': list(ids), 'start': start_year, 'end': end_year})
        if get is not None:
            get(bls.API_URL, {})          # the offline getter must refuse instead of touching the network
        return {sid: _series('2026-11') for sid in ids}

    def fake_catalog(*, get=None, cache_dir=None, year=None):
        if get is not None:
            get(bls.API_URL, {})
        return [dict(c) for c in CATALOG]

    def fake_week(monday, *, fetch=True, cache_dir=None, **kw):
        state.week_calls.append({'monday': monday, 'fetch': fetch, 'cache_dir': cache_dir})
        return [dict(r) for r in state.nasdaq_rows], None

    def fake_official(release_list, *, fetch=True, today=None, cache_path=None, **kw):
        return {'CPIAUCSL': _levels(300.0), 'CPILFESL': _levels(320.0)}, None

    monkeypatch.setattr(bls, 'fetch_series', fake_fetch_series)
    monkeypatch.setattr(bls, 'load_catalog', fake_catalog)
    monkeypatch.setattr(nasdaq, 'fetch_week', fake_week)
    monkeypatch.setattr(official_values, 'fetch_official', fake_official)
    monkeypatch.setattr(release_calendar, 'load_state', lambda *a, **k: {'schema_version': 1, 'sources': {
        'cpi': {'events': state.events}}})
    monkeypatch.setattr(fed.monitor, 'decision_days', lambda store=None, today=None: state.meetings)
    state.rates = pd.Series([3.75], index=pd.to_datetime(['2026-11-30']))
    state.rate_days = []

    def fake_load_series(data_dir, day):
        state.rate_days.append(day)
        return {'rate': state.rates.loc[:day.isoformat()]}, {}, []
    monkeypatch.setattr(fed.live, 'load_series', fake_load_series)

    def run(n=2, now=NOW, **kw):
        (state.data / 'fed_decision_history.json').write_text(json.dumps(state.fed))
        return build.backfill(n, now, **({'fetch': True, 'root': state.root, 'data_dir': state.data} | kw))

    state.run = run
    return state


def _files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob('*.json'))


def test_backfill_creates_review_only_records_flagged_backfilled(env):
    assert env.run(2) == []
    assert _files(env.root) == ['cpi/cpi-2026-10.json', 'cpi/cpi-2026-11.json',
                                'fomc/fomc-2026-10-28.json', 'fomc/fomc-2026-12-09.json']
    for rec in load_all(env.root):
        assert rec['backfilled'] is True and rec['preview'] is None
        assert rec['review'] is not None and rec['review']['updated_at'] == NOW.isoformat()
        assert 'preview_history' not in rec
    cpi = load_record('cpi', 'cpi-2026-11', env.root)
    assert cpi['ours_basis'] == 'month-end'
    assert cpi['review']['scoreboard']['headline']['mom']['actual'] == pytest.approx((315 / 314 - 1) * 100)
    assert cpi['review']['fixed_lines'] is not None
    assert cpi['review']['miss_by_category'] is None                  # no preview: never filled
    fomc = load_record('fomc', 'fomc-2026-10-28', env.root)
    assert fomc['review']['decision'] == '-25 bp'                     # postmortem when no Nasdaq page is cached
    assert fomc['review']['postmortem']['meeting_date'] == '2026-10-28'
    assert 'ours_basis' not in fomc


def test_month_end_history_sets_ours_and_missing_stays_none(env):
    env.run(2)
    sb = load_record('cpi', 'cpi-2026-11', env.root)['review']['scoreboard']
    assert sb['headline']['yoy']['ours'] == pytest.approx(3.20)          # last November row
    assert sb['core']['yoy']['ours'] == pytest.approx(2.70)
    actual = sb['headline']['yoy']['actual']
    assert sb['headline']['yoy']['miss_ours'] == pytest.approx(3.20 - actual)
    assert sb['headline']['mom']['ours'] is None and sb['headline']['mom']['miss_ours'] is None  # no m/m stored
    oct_rec = load_record('cpi', 'cpi-2026-10', env.root)
    assert oct_rec['ours_basis'] == 'month-end'
    for agg in ('headline', 'core'):
        for m in ('mom', 'yoy'):
            cell = oct_rec['review']['scoreboard'][agg][m]
            assert cell['ours'] is None and cell['miss_ours'] is None
            assert cell['actual'] is not None


def test_missing_history_file_gives_none_ours(env):
    (env.data / 'inflation_daily_nowcast_history.csv').unlink()
    assert env.run(1) == []
    sb = load_record('cpi', 'cpi-2026-11', env.root)['review']['scoreboard']
    assert all(sb[a][m]['ours'] is None for a in sb for m in sb[a])


def test_second_backfill_leaves_existing_records_untouched(env, capsys):
    env.run(2)
    before = {p: (env.root / p).read_bytes() for p in _files(env.root)}
    env.fed = []                                                          # different inputs on the rerun
    env.run(2)
    assert {p: (env.root / p).read_bytes() for p in _files(env.root)} == before
    assert capsys.readouterr().out.splitlines()[-1] == '[desk] backfill: 4 events, 0 saved, 0 notices'


def test_existing_live_record_is_never_overwritten(env):
    rec = new_record('cpi', 'cpi-2026-11', 'CPI · November 2026', '2026-11',
                     datetime(2026, 12, 10, 8, 30, tzinfo=ET))
    rec['preview'] = {'snapshot': {'headline_yoy': 9.9}}
    path = save_record(rec, env.root)
    text = path.read_text()
    env.run(2)
    assert path.read_text() == text
    assert load_record('cpi', 'cpi-2026-10', env.root)['backfilled'] is True


def test_unreadable_record_is_left_alone_with_one_notice(env):
    path = env.root / 'cpi' / 'cpi-2026-11.json'
    path.parent.mkdir(parents=True)
    path.write_text('{not json')
    notices = env.run(2)
    assert notices == ['Release desk: CPI record unreadable; left unchanged']
    assert path.read_text() == '{not json'
    assert load_record('cpi', 'cpi-2026-10', env.root) is not None


def test_reference_without_a_release_is_never_created(env):
    # The 2025-10 CPI was never released: the calendar has no event for it.
    env.events = {'2025-08': '2025-09-11T08:30:00-04:00', '2025-09': '2025-10-24T08:30:00-04:00',
                  '2025-11': '2025-12-18T08:30:00-05:00', '2025-12': '2026-01-13T08:30:00-05:00'}
    env.meetings = ()
    env.run(3, now=datetime(2026, 1, 14, 12, 0, tzinfo=ET))
    assert _files(env.root) == ['cpi/cpi-2025-09.json', 'cpi/cpi-2025-11.json', 'cpi/cpi-2025-12.json']


def test_old_nasdaq_pages_come_from_the_cache_only(env):
    env.nasdaq_rows = [{'name': 'CPI', 'et_date': '2026-12-10', 'time': '08:30', 'actual': None,
                        'consensus': CONS_HEADLINE, 'previous': '0.2%'},
                       {'name': 'Fed Interest Rate Decision', 'et_date': '2026-12-09', 'time': '14:00',
                        'actual': '3.50%', 'consensus': '3.50%', 'previous': '3.75%'}]
    env.run(2)
    assert env.week_calls and all(c['fetch'] is False for c in env.week_calls)
    assert all(c['cache_dir'] == env.data / 'nasdaq_calendar' for c in env.week_calls)
    cpi = load_record('cpi', 'cpi-2026-11', env.root)['review']['scoreboard']
    assert cpi['headline']['mom']['consensus'] == pytest.approx(0.47)
    assert load_record('cpi', 'cpi-2026-10', env.root)['review']['scoreboard']['headline']['mom']['consensus'] is None
    assert load_record('fomc', 'fomc-2026-12-09', env.root)['review']['decision'] == '3.50%'


def test_no_fetch_backfill_never_touches_bls_network(env):
    env.run(1, fetch=False)                                   # fake getters call the offline getter
    rec = load_record('cpi', 'cpi-2026-11', env.root)
    assert rec['review']['fixed_lines'] is None and 'fixed_lines' in rec['review']['pending']


def test_printed_output_is_counts_only(env, capsys):
    env.nasdaq_rows = [{'name': 'CPI', 'et_date': '2026-12-10', 'time': '08:30', 'actual': None,
                        'consensus': CONS_HEADLINE, 'previous': '0.2%'}]
    env.run(2)
    out = capsys.readouterr().out
    assert out == '[desk] backfill: 4 events, 4 saved, 0 notices\n'


def test_failing_event_gives_notice_and_writes_no_empty_record(env, monkeypatch):
    import desk.kinds.cpi as cpi

    def boom(*a, **k):
        raise RuntimeError('broken')
    monkeypatch.setattr(cpi, 'build_review', boom)
    notices = env.run(2)
    assert notices == ['Release desk: CPI backfill unavailable']
    assert _files(env.root) == ['fomc/fomc-2026-10-28.json', 'fomc/fomc-2026-12-09.json']


def test_live_review_keeps_month_end_ours_for_a_backfilled_record(env):
    env.run(1)
    rec = load_record('cpi', 'cpi-2026-11', env.root)
    assert rec['review']['pending'] == ['fed']           # inside the review window: live runs rebuild it
    build.build_desk(datetime(2026, 12, 11, 10, 0, tzinfo=ET), results=None, release_nowcast=None, fetch=True,
                     save=True, root=env.root, site_dir=env.site, data_dir=env.data)
    rec = load_record('cpi', 'cpi-2026-11', env.root)
    assert rec['review']['updated_at'].startswith('2026-12-11')
    assert rec['backfilled'] is True and rec['preview'] is None
    assert rec['review']['scoreboard']['headline']['yoy']['ours'] == pytest.approx(3.20)


def test_backfilled_records_render(env, tmp_path):
    env.run(2)
    render_site(load_all(env.root), env.site, NOW)
    for name in ('cpi-2026-11', 'cpi-2026-10', 'fomc-2026-10-28', 'fomc-2026-12-09'):
        html = (env.site / f'{name}.html').read_text()
        assert 'Added at launch; no preview.' in html and 'Review not recorded yet.' not in html
    assert 'ours basis: month-end' in (env.site / 'cpi-2026-11.html').read_text()
    assert 'cpi-2026-10.html' in (env.site / 'archive.html').read_text()


def test_cli_backfill_flag(monkeypatch, tmp_path):
    monkeypatch.setattr(build, 'ROOT', tmp_path)                 # no .env
    monkeypatch.setenv('BLS_API_KEY', 'k')
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')
    calls = []
    monkeypatch.setattr(build, 'backfill', lambda n, now, **kw: calls.append((n, kw)) or [])
    monkeypatch.setattr(build, 'build_desk', lambda *a, **k: pytest.fail('backfill must not run the daily build'))
    assert build.main(['--backfill', '6']) == 0
    assert calls == [(6, {'fetch': True, 'save': True})]
    monkeypatch.delenv('GITHUB_ACTIONS')
    assert build.main(['--backfill', '6']) == 0 and calls[-1] == (6, {'fetch': True, 'save': False})
    assert build.main(['--backfill', '6', '--save']) == 0 and calls[-1] == (6, {'fetch': True, 'save': True})
    with pytest.raises(SystemExit):
        build.main(['--backfill', '6', '--no-fetch'])


def test_cli_backfill_refuses_without_a_bls_key(monkeypatch, tmp_path, capsys):
    # Without a key BLS truncates requests (25 series): a keyless backfill would freeze half-empty reviews.
    monkeypatch.setattr(build, 'ROOT', tmp_path)
    monkeypatch.setenv('BLS_API_KEY', ' ')
    monkeypatch.setattr(build, 'backfill', lambda *a, **k: pytest.fail('must not backfill without a key'))
    assert build.main(['--backfill', '6']) != 0
    out = capsys.readouterr()
    assert 'BLS_API_KEY' in out.err and out.out == ''


def test_backfill_without_save_writes_nothing_but_renders(env):
    env.run(2, save=False, site_dir=env.site)
    assert not env.root.exists() or not _files(env.root)
    assert (env.site / 'cpi-2026-11.html').exists()


def test_backfill_renders_the_site(env):
    env.run(2, site_dir=env.site)
    for name in ('cpi-2026-11', 'fomc-2026-12-09', 'index', 'archive'):
        assert (env.site / f'{name}.html').exists()


def test_meeting_without_postmortem_or_nasdaq_gets_the_rate_decision(env):
    env.fed = []
    env.rates = pd.Series([4.00, 4.00, 3.75, 3.75],
                          index=pd.to_datetime(['2026-10-26', '2026-10-27', '2026-10-28', '2026-10-29']))
    env.run(2)
    review = load_record('fomc', 'fomc-2026-10-28', env.root)['review']
    assert review['decision'] == '-25 bp'
    assert review['pending'] == [] and review['unavailable'] == ['scores']   # past its review window
    assert load_record('fomc', 'fomc-2026-12-09', env.root)['review']['decision'] is None   # no row after
    # a past meeting reads the series as of a week later (load_series drops series stale as of `day`)
    assert date(2026, 11, 4) in env.rate_days and date(2026, 12, 10) in env.rate_days


def test_sections_that_cannot_fill_become_unavailable_not_pending(env):
    later = datetime(2026, 12, 20, 12, 0, tzinfo=ET)     # every event is past its seven-day review window
    env.run(2, now=later)                                # no Fed history pair around the prints: fed cannot fill
    for rec in load_all(env.root):
        assert rec['review']['pending'] == []
    cpi = load_record('cpi', 'cpi-2026-11', env.root)['review']
    assert cpi['unavailable'] == ['fed']
    fomc = load_record('fomc', 'fomc-2026-10-28', env.root)['review']
    assert fomc['unavailable'] == []
    render_site(load_all(env.root), env.site, later)
    html = (env.site / 'cpi-2026-11.html').read_text()
    assert 'Not available: fed.' in html and 'Pending:' not in html


def test_event_inside_the_review_window_keeps_pending_for_live_runs(env):
    env.run(2)                                           # NOW: CPI 2026-11 released today, FOMC 12-09 yesterday
    cpi = load_record('cpi', 'cpi-2026-11', env.root)['review']
    assert cpi['pending'] == ['fed'] and 'unavailable' not in cpi
    assert load_record('cpi', 'cpi-2026-10', env.root)['review']['unavailable'] == ['fed']


def test_live_fomc_review_uses_the_rate_decision_last(env):
    env.fed = []
    env.rates = pd.Series([4.00, 3.75], index=pd.to_datetime(['2026-10-27', '2026-10-29']))
    (env.data / 'fed_decision_history.json').write_text('[]')
    build.build_desk(datetime(2026, 10, 29, 10, 0, tzinfo=ET), results=None, release_nowcast=None, fetch=True,
                     save=True, root=env.root, site_dir=env.site, data_dir=env.data)
    review = load_record('fomc', 'fomc-2026-10-28', env.root)['review']
    assert review['decision'] == '-25 bp' and review['pending'] == ['scores']
    assert 'unavailable' not in review                                 # live reviews keep pending
