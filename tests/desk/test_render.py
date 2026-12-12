import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from desk.render import render_site
from desk.records import new_record

ET = ZoneInfo('America/New_York')
CPI_AT = datetime(2026, 12, 10, 8, 30, tzinfo=ET)       # Thursday
FOMC_AT = datetime(2026, 12, 9, 14, 0, tzinfo=ET)
NOW = datetime(2026, 12, 10, 7, 0, tzinfo=ET)
AFTER = datetime(2026, 12, 10, 12, 0, tzinfo=ET)


def _cell(c, o=None, last=None):
    return {'ours': o, 'consensus': c, 'last': last}


def _preview():
    sb = {a: {'mom': _cell(0.3, 0.28, 0.2), 'yoy': _cell(None, 2.9, 2.8)} for a in ('headline', 'core')}
    return {'reference': '2026-11', 'scoreboard': sb, 'as_of': (CPI_AT - timedelta(days=1)).isoformat(),
            'drivers': [{'item': 'oer', 'label': 'OER <b>', 'group': 'shelter', 'weight': 0.26, 'ours_yoy': 3.1,
                         'ours_mom': 0.3, 'last_mom': 0.25, 'contrib_change_pp': 0.013},
                        {'item': 'other', 'label': 'Other', 'group': 'x', 'weight': 0.1, 'ours_yoy': None,
                         'ours_mom': None, 'last_mom': None, 'contrib_change_pp': None}],
            'hf_check': [{'item': 'energy', 'input': 'g', 'label': 'Gasoline', 'source': 'EIA', 'unit': '%',
                          'input_change_pct': 3.2, 'item_ours_mom': 1.0, 'item_3m_avg_mom': 0.5, 'agrees': True},
                         {'item': 'electricity', 'input': 'e', 'label': 'Electricity', 'source': 'EIA', 'unit': '%',
                          'input_change_pct': 1.0, 'item_ours_mom': 1.0, 'item_3m_avg_mom': 0.5, 'agrees': None},
                         {'item': 'x', 'input': 'x', 'label': 'Jet fuel', 'source': 'EIA', 'unit': '%',
                          'input_change_pct': -1.0, 'item_ours_mom': 1.0, 'item_3m_avg_mom': 0.5, 'agrees': False}],
            'path': {'first': {}, 'final': {}, 'points': [
                {'as_of': CPI_AT.isoformat(), 'headline_mom': 0.28, 'core_mom': 0.27, 'headline_yoy': 2.9,
                 'core_yoy': None},
                {'as_of': None, 'headline_mom': 0.29, 'core_mom': 0.3, 'headline_yoy': 3.0, 'core_yoy': 3.1}]},
            'snapshot': {}}


def _entry(name='Airfare', sa=True, parent=None):
    return {'code': 'X', 'name': name, 'mom': 1.234, 'yoy': 2.0, 'z': 3.21, 'contrib_core_bp': 1.26,
            'contrib_bp': 1.0, 'note': 'high', 'parent_name': parent, 'sa': sa}


def _review():
    sc = {a: {m: {'actual': 0.31, 'ours': 0.28, 'consensus': None, 'miss_ours': -0.03, 'miss_consensus': None}
              for m in ('mom', 'yoy')} for a in ('headline', 'core')}
    line = {'code': 'SEEE04', 'label': 'Smartphones', 'mom': -1.5, 'yoy': -4.0, 'm3_ann': None, 'weight': 0.2,
            'contrib_bp': -0.4, 'sa': False}
    fed = {'market_before': {'meeting_date': '2026-12-09', 'generated_at': '2026-12-08T10:00:00-05:00',
                             'probabilities': {'cut': 0.1, 'hold': 0.82, 'hike': 0.08}, 'expected_bps': -1.5,
                             'call': 'hold'},
           'market_after': None, 'model_before': None, 'model_after': None}
    un = {'core': [_entry('<script>alert(1)</script>', True, 'Parent')], 'outside_core': [],
          'core_contributors': [_entry(sa=False)], 'core_change_contributors': []}
    return {'reference': '2026-11', 'scoreboard': sc, 'fixed_lines': [line], 'watchlist': [], 'unusual': un,
            'miss_by_category': [{'item': 'oer', 'label': 'OER', 'group': 's', 'weight': 0.26, 'ours_yoy': 3.1,
                                  'actual_yoy': 3.0, 'miss_pp': 0.026}],
            'fed': fed, 'pending': ['unusual', 'fed'], 'updated_at': AFTER.isoformat()}


def _cpi(preview=None, review=None, **extra):
    r = new_record('cpi', 'cpi-2026-11', 'CPI · November 2026', '2026-11', CPI_AT)
    r.update(preview=preview, review=review, **extra)
    return r


def _fomc(preview=None, review=None):
    r = new_record('fomc', 'fomc-2026-12-09', 'FOMC · December 2026', '2026-12-09', FOMC_AT)
    r.update(preview=preview, review=review)
    return r


def _page(tmp_path, rec, now, name=None):
    render_site([rec], tmp_path, now)
    return (tmp_path / (name or f"{rec['event_id']}.html")).read_text()


def test_pinned_copy_states(tmp_path):
    assert 'Preview builds on each run until the release.' in _page(tmp_path, _cpi(), NOW)
    assert 'Review after the 8:30 ET release.' in _page(tmp_path, _cpi(), NOW)
    assert 'No pre-release run recorded.' in _page(tmp_path, _cpi(), AFTER)
    assert 'Review after the 2:00 ET decision.' in _page(tmp_path, _fomc(), FOMC_AT - timedelta(hours=3))
    assert 'Added at launch; no preview.' in _page(tmp_path, _cpi(backfilled=True), AFTER)
    html = _page(tmp_path, _cpi(_preview(), _review()), AFTER)
    assert 'Pending: unusual, fed.' in html
    assert 'Consensus' in html


def test_cpi_numbers_dashes_and_marks(tmp_path):
    html = _page(tmp_path, _cpi(_preview(), _review(), ours_basis='month-end'), AFTER)
    assert '+0.28' in html and '-0.03' in html
    assert '▲ agrees' in html and '▼ disagrees' in html
    assert '<td>Electricity</td><td>EIA</td><td>+1.00%</td><td>+1.00</td><td>+0.50</td><td>—</td>' in html
    assert '<td>Headline y/y</td><td>+2.90</td><td>—</td><td>+2.80</td>' in html   # missing y/y consensus
    assert '<td>26.0%</td>' in html and '<td>+3.2</td>' in html and '<td>-0.40' not in html
    assert '<td>0.20</td>' in html                    # unsigned line weight
    assert 'NSA' in html and '>SA<' in html
    assert '-1.50' in html and '+1.3' in html        # NSA line m/m; bp 1 decimal
    assert '82%' in html and '2026-12-09' in html    # whole percent; meeting_date shown
    assert 'month-end' in html and 'in Parent' in html


def test_escaping_and_no_external_or_script(tmp_path):
    html = _page(tmp_path, _cpi(_preview(), _review()), AFTER)
    assert '<script' not in html.lower() and '&lt;script&gt;' in html
    assert 'OER &lt;b&gt;' in html and '<b>' not in html
    for f in tmp_path.glob('*'):
        text = f.read_text()
        assert not re.search(r'https?://|//cdn', text)


def test_fomc_pages(tmp_path):
    prev = {'generated_at': '2026-12-09T09:00:00-05:00', 'current_range': '3.50–3.75%', 'as_of': '2026-12-09T09:00:00-05:00',
            'views': {'observed': {'label': 'Observed data', 'call': 'hold',
                                   'probabilities': {'cut': 0.05, 'hold': 0.9, 'hike': 0.05}},
                      'market': {'label': 'Market', 'call': None, 'probabilities': None}}}
    pm = {'actual': 'hold', 'actual_bps': 0, 'actual_date': '2026-12-10',
          'views': {'observed': {'label': 'Observed data', 'forecast': 'hold', 'forecast_score': 90.0,
                                 'probability_of_actual': 0.9, 'correct': True, 'brier': 0.02}}}
    html = _page(tmp_path, _fomc(prev, {'decision': '3.75%', 'postmortem': pm, 'pending': ['scores']}),
                 FOMC_AT + timedelta(hours=3))
    assert '3.50–3.75%' in html and '90%' in html and 'Decision: 3.75%' in html
    assert 'Pending: scores.' in html and '0.02' in html


def test_index_week_recent_and_archive(tmp_path):
    week, last_week = _cpi(), _cpi()
    last_week.update(event_id='cpi-2026-10', title='CPI · October 2026',
                     release_at=(CPI_AT - timedelta(days=30)).isoformat(), review={'pending': []})
    old = [dict(last_week, event_id=f'cpi-old{i}', title=f'Old {i}',
                release_at=(CPI_AT - timedelta(days=60 + i)).isoformat()) for i in range(12)]
    fomc = _fomc()
    render_site([week, last_week, fomc, *old], tmp_path, NOW)
    idx = (tmp_path / 'index.html').read_text()
    this_week, recent = idx.split('Recent reviews')
    assert 'cpi-2026-11.html' in this_week and 'fomc-2026-12-09.html' in this_week
    assert 'cpi-2026-10.html' in recent and recent.count('<a href="cpi-') == 10
    assert 'cpi-old11' not in idx
    arc = (tmp_path / 'archive.html').read_text()
    assert arc.index('>CPI<') < arc.index('>FOMC<')
    assert arc.index('December 2026') < arc.index('November 2026')


def test_returns_paths_and_copies_css(tmp_path):
    paths = render_site([_cpi()], tmp_path, NOW)
    assert {p.name for p in paths} == {'index.html', 'archive.html', 'cpi-2026-11.html', 'style.css'}
    assert (tmp_path / 'style.css').read_text().strip()


def test_fomc_unscored_and_pending_postmortem(tmp_path):
    pm = {'status': 'pending', 'text': 'Awaiting the decision.', 'actual': None,
          'views': {'market': {'label': 'Market <i>', 'status': 'unscored', 'text': 'No recorded pre-decision forecast.'}}}
    html = _page(tmp_path, _fomc(None, {'decision': None, 'postmortem': pm, 'pending': ['decision']}),
                 FOMC_AT + timedelta(hours=3))
    assert 'unscored No recorded pre-decision forecast.' in html
    assert 'Postmortem: pending Awaiting the decision.' in html
    assert 'Actual:' not in html and 'Market &lt;i&gt;' in html


def test_unusual_headline_contribution_column(tmp_path):
    rev = _review()
    rev['unusual']['outside_core'] = [dict(_entry('Outside'), contrib_core_bp=None, contrib_bp=2.5)]
    html = _page(tmp_path, _cpi(_preview(), rev), AFTER)
    assert 'Headline contrib bp' in html
    assert '<td>Outside</td><td>+1.23</td><td>+2.00</td><td>+3.2</td><td>—</td><td>+2.5</td>' in html


def test_review_not_recorded_and_backfilled_with_review(tmp_path):
    assert 'Review not recorded yet.' in _page(tmp_path, _cpi(), AFTER)
    html = _page(tmp_path, _cpi(None, _review(), backfilled=True), AFTER)
    assert 'Added at launch; no preview.' in html and 'Miss by category' in html


def test_week_boundaries(tmp_path):
    def at(day):
        return datetime(2026, 12, day, 9, 0, tzinfo=ET)
    recs = []
    for eid, day in (('prev-sun', 6), ('mon', 7), ('sun', 13), ('next-mon', 14)):
        r = new_record('cpi', eid, eid, '2026-11', at(day))
        recs.append(r)
    render_site(recs, tmp_path, NOW)
    idx = (tmp_path / 'index.html').read_text()
    assert 'href="sun.html"' in idx and 'href="mon.html"' in idx
    assert 'prev-sun.html' not in idx and 'next-mon.html' not in idx


def test_unavailable_sections_copy(tmp_path):
    rev = _review() | {'pending': [], 'unavailable': ['fed', '<x>']}
    html = _page(tmp_path, _cpi(None, rev, backfilled=True), AFTER)
    assert 'Not available: fed, &lt;x&gt;.' in html and 'Pending:' not in html
    assert 'Not available' not in _page(tmp_path, _cpi(_preview(), _review()), AFTER)
