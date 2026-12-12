"""CPI desk kind: preview and review sections from synthetic inputs (no real consensus figures)."""
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from desk.cpi_detail import build_detail
from desk.cpi_nowcast import mom_from_yoy
from desk.kinds import cpi
from desk.records import ET, merge_preview, new_record

REF = '2026-11'
RELEASE_AT = datetime(2026, 12, 10, 8, 30, tzinfo=ET)
META = {'oer': {'label': "Owners' Equivalent Rent", 'group': 'shelter', 'weight': 0.3},
        'other_shelter': {'label': 'Other Shelter', 'group': 'shelter', 'weight': 0.1},
        'energy': {'label': 'Energy', 'group': 'energy', 'weight': 0.1},
        'used_vehicles': {'label': 'Used Cars & Trucks', 'group': 'core_goods', 'weight': 0.05}}
CONSENSUS = {'headline_mom': 0.3, 'core_mom': 0.2, 'headline_yoy': 2.9, 'core_yoy': 2.7}


def levels(moms, end='2026-10'):
    """Month-start level series ending at ``end`` built from m/m percent changes."""
    idx = pd.period_range(end=end, periods=len(moms) + 1, freq='M').to_timestamp()
    vals = [100.0]
    for m in moms:
        vals.append(vals[-1] * (1 + m / 100))
    return pd.Series(vals, index=idx)


SERIES = {'SEHC': levels([0.3] * 24), 'SA0E': levels([0.0] * 21 + [0.1, 0.2, 0.3]),
          'SA0': levels([0.25] * 24), 'SA0L1E': levels([0.2] * 24)}
NOWCAST = {'reference': REF, 'headline_yoy': 3.0, 'core_yoy': 2.6, 'headline_mom': 0.28,
           'core_mom': 0.21, 'items_yoy': {'oer': 3.9, 'other_shelter': 2.0, 'energy': 5.0}}


def preview(consensus=CONSENSUS, hf=(), history=()):
    ctx = cpi.item_context(SERIES, REF, item_codes={'oer': 'SEHC', 'energy': 'SA0E'})
    return cpi.build_preview(REF, NOWCAST, META, ctx, consensus, list(hf), list(history))


def test_event_id_title_and_events_window():
    assert cpi.event_id('2026-11') == 'cpi-2026-11'
    assert cpi.title('2026-11') == 'CPI · November 2026'
    events = {'2026-10': '2026-11-13T08:30:00-05:00', '2026-11': '2026-12-10T08:30:00-05:00',
              '2026-12': '2027-01-13T08:30:00-05:00'}
    out = cpi.events(events, date(2026, 12, 17))
    assert out == [('2026-11', datetime.fromisoformat('2026-12-10T08:30:00-05:00'))]
    assert cpi.events(events, date(2026, 12, 18)) == []
    assert [r for r, _ in cpi.events(events, date(2026, 12, 3))] == ['2026-11']


def test_item_bls_code_mapping():
    assert cpi.ITEM_BLS_CODE['oer'] == 'SEHC'
    assert cpi.ITEM_BLS_CODE['energy'] == 'SA0E'
    assert cpi.ITEM_BLS_CODE['used_vehicles'] == 'SETA02'
    for residual in ('other_shelter', 'mv_insurance', 'other_services', 'other_core_goods'):
        assert residual not in cpi.ITEM_BLS_CODE
    assert len(cpi.ITEM_BLS_CODE) == 13
    meta = cpi.load_item_meta()
    assert len(meta) == 17 and sum(m['weight'] for m in meta.values()) == pytest.approx(1.0)
    assert meta['energy']['label'] == 'Energy' and meta['energy']['group'] == 'energy'


def test_config_files_pinned():
    lines = cpi.load_lines()
    assert [ln['code'] for ln in lines] == [
        'SA0', 'SA0L1E', 'SACL1E', 'SASLE', 'SAH1', 'SEHA', 'SEHC', 'SAS2RS', 'SAF1', 'SA0E',
        'SAF11', 'SEFV', 'SETA01', 'SETA02', 'SAA', 'SAM2', 'SAS4', 'SETE', 'SETG01', 'SETB01',
        'SEHF01']
    assert lines[7]['label'] == 'Services ex shelter (supercore proxy)'
    assert cpi.load_watchlist() == [{'code': 'SEEE04', 'label': 'Smartphones'}]
    rows = cpi.load_hf_inputs()
    assert [(r['item'], r['input'], r['source']) for r in rows] == [
        ('energy', 'gasoline_retail', 'daily_hf'), ('energy', 'oil_wti', 'daily_hf'),
        ('energy', 'nat_gas', 'daily_hf'), ('energy', 'electricity_price', 'daily_hf'),
        ('airfares', 'jet_fuel', 'daily_hf'), ('transport_services', 'oil_wti', 'daily_hf'),
        ('used_vehicles', 'manheim_yoy', 'monthly')]
    assert rows[-1]['column'] == 'manheim_yoy'


def test_preview_scoreboard_and_drivers():
    p = preview()
    sb = p['scoreboard']
    assert sb['headline']['mom'] == {'ours': 0.28, 'consensus': 0.3, 'last': pytest.approx(0.25)}
    assert sb['core']['yoy']['ours'] == 2.6 and sb['core']['yoy']['consensus'] == 2.7
    drivers = {d['item']: d for d in p['drivers']}
    assert list(drivers) == list(META)
    s = SERIES['SEHC']
    ours = mom_from_yoy(3.9, s[pd.Timestamp('2025-11-01')], s[pd.Timestamp('2026-10-01')])
    oer = drivers['oer']
    assert oer['ours_mom'] == pytest.approx(ours)
    assert oer['last_mom'] == pytest.approx(0.3)
    assert oer['contrib_change_pp'] == pytest.approx(0.3 * (ours - 0.3))
    assert (oer['label'], oer['group']) == ("Owners' Equivalent Rent", 'shelter')
    assert drivers['other_shelter']['ours_mom'] is None
    assert drivers['other_shelter']['contrib_change_pp'] is None
    assert drivers['used_vehicles']['ours_mom'] is None  # no nowcast, no series
    assert p['snapshot'] == {'headline_mom': 0.28, 'core_mom': 0.21, 'headline_yoy': 3.0,
                             'core_yoy': 2.6, 'items_yoy': NOWCAST['items_yoy']}


def test_hf_check_agrees_flag():
    hf = [{'item': 'energy', 'input': 'gasoline_retail', 'label': 'Gasoline', 'source': 'daily_hf',
           'input_change_pct': 5.0, 'unit': '%'},
          {'item': 'energy', 'input': 'nat_gas', 'label': 'Natural gas', 'source': 'daily_hf',
           'input_change_pct': -3.0, 'unit': '%'},
          {'item': 'used_vehicles', 'input': 'manheim_yoy', 'label': 'Manheim', 'source': 'monthly',
           'input_change_pct': 1.0, 'unit': 'pp'}]
    rows = preview(hf=hf)['hf_check']
    gas, gasn, used = rows
    energy_ours = {d['item']: d for d in preview()['drivers']}['energy']['ours_mom']
    assert energy_ours > 0.2  # 3m avg of 0.1, 0.2, 0.3
    assert gas['item_ours_mom'] == pytest.approx(energy_ours)
    assert gas['item_3m_avg_mom'] == pytest.approx(0.2)
    assert gas['agrees'] is True
    assert gasn['agrees'] is False
    assert used['agrees'] is None  # no forecast for the item


def test_hf_inputs_changes_from_frames():
    days = pd.date_range('2026-10-01', '2026-11-30', freq='D')
    daily = pd.DataFrame({'gasoline_retail': [3.0 if d.month == 10 else 3.15 for d in days]}, index=days)
    monthly = pd.DataFrame({'manheim_yoy': [1.0, 2.5]},
                           index=pd.to_datetime(['2026-10-01', '2026-11-01']))
    rows = [{'item': 'energy', 'input': 'gasoline_retail', 'label': 'Gasoline', 'source': 'daily_hf',
             'column': 'gasoline_retail'},
            {'item': 'energy', 'input': 'nat_gas', 'label': 'Gas', 'source': 'daily_hf', 'column': 'nat_gas'},
            {'item': 'used_vehicles', 'input': 'manheim_yoy', 'label': 'Manheim', 'source': 'monthly',
             'column': 'manheim_yoy'}]
    out = cpi.hf_inputs(rows, daily, monthly, REF)
    assert out[0]['input_change_pct'] == pytest.approx(5.0) and out[0]['unit'] == '%'
    assert out[1]['input_change_pct'] is None
    assert out[2]['input_change_pct'] == pytest.approx(1.5) and out[2]['unit'] == 'pp'
    assert [r['input_change_pct'] for r in cpi.hf_inputs(rows, None, None, REF)] == [None] * 3


def test_preview_path_first_to_final():
    hist = [{'as_of': '2026-12-01T10:00:00-05:00', 'headline_mom': 0.2, 'core_mom': 0.2,
             'headline_yoy': 2.9, 'core_yoy': 2.5, 'items_yoy': {}},
            {'as_of': '2026-12-05T10:00:00-05:00', 'headline_mom': 0.25, 'core_mom': 0.2,
             'headline_yoy': 2.95, 'core_yoy': 2.55, 'items_yoy': {}}]
    path = preview(history=hist)['path']
    assert path['first']['headline_mom'] == 0.2 and path['first']['as_of'] == hist[0]['as_of']
    assert path['final']['headline_mom'] == 0.28 and path['final']['as_of'] is None
    assert len(path['points']) == 3 and 'items_yoy' not in path['points'][0]
    empty = preview()['path']
    assert empty['first'] == empty['final']


def test_preview_missing_when_first_run_is_after_release():
    record = new_record('cpi', cpi.event_id(REF), cpi.title(REF), REF, RELEASE_AT)
    record = merge_preview(record, preview(), RELEASE_AT + timedelta(hours=6))
    assert record['preview'] is None
    assert record.get('preview_history', []) == []


def test_scoreboard_without_yoy_consensus():
    p = preview(consensus={'headline_mom': 0.3})
    assert p['scoreboard']['headline']['yoy']['consensus'] is None
    assert p['scoreboard']['core']['mom']['consensus'] is None
    record = frozen_record(p)
    actuals = {'headline_mom': 0.4, 'core_mom': 0.3, 'headline_yoy': 3.1, 'core_yoy': 2.7}
    r = cpi.build_review(REF, record, None, None, {'headline_mom': 0.3}, actuals, [], RELEASE_AT,
                         cpi.load_lines(), cpi.load_watchlist())
    hm = r['scoreboard']['headline']['mom']
    assert hm['consensus'] == 0.3
    assert hm['miss_consensus'] == pytest.approx(0.3 - 0.4)
    assert hm['miss_ours'] == pytest.approx(0.28 - 0.4)
    hy = r['scoreboard']['headline']['yoy']
    assert hy['consensus'] is None and hy['miss_consensus'] is None
    assert hy['miss_ours'] == pytest.approx(3.0 - 3.1)


def frozen_record(p=None):
    record = new_record('cpi', cpi.event_id(REF), cpi.title(REF), REF, RELEASE_AT)
    return merge_preview(record, p or preview(), RELEASE_AT - timedelta(hours=12))


ACTUALS = {'headline_mom': 0.4, 'core_mom': 0.3, 'headline_yoy': 3.1, 'core_yoy': 2.7}


def test_review_without_bls_detail_marks_pending():
    r = cpi.build_review(REF, frozen_record(), None, None, CONSENSUS, ACTUALS, [], RELEASE_AT,
                         cpi.load_lines(), cpi.load_watchlist())
    assert {'fixed_lines', 'unusual', 'watchlist', 'miss_by_category'} <= set(r['pending'])
    assert 'scoreboard' not in r['pending']
    assert r['scoreboard']['core']['mom']['actual'] == 0.3
    assert r['scoreboard']['core']['mom']['ours'] == 0.21
    assert r['fixed_lines'] is None and r['unusual'] is None and r['watchlist'] is None
    missing = cpi.build_review(REF, frozen_record(), None, None, CONSENSUS,
                               dict(ACTUALS, core_yoy=None), [], RELEASE_AT, [], [])
    assert 'scoreboard' in missing['pending']


def test_actuals_from_levels_with_fallback():
    lv = {'CPIAUCSL': {'2025-11-01': 100.0, '2026-10-01': 102.0, '2026-11-01': 102.51},
          'CPILFESL': {}}
    out = cpi.actuals_from_levels(lv, REF, fallback={'core_mom': 0.2, 'headline_mom': 9.9})
    assert out['headline_mom'] == pytest.approx(0.5)
    assert out['headline_yoy'] == pytest.approx(2.51)
    assert out['core_mom'] == 0.2 and out['core_yoy'] is None


def fed_rec(generated_at, market_as_of, cpi_period, hike, meeting='2027-01-27'):
    view = {'available': True, 'probabilities': {'cut': 0.0, 'hold': 1 - hike, 'hike': hike},
            'call': 'hike' if hike > 0.5 else 'hold'}
    return {'schema_version': 2, 'as_of': generated_at[:10], 'generated_at': generated_at,
            'meeting_date': meeting,
            'views': {'observed': dict(view, provenance={'cpi': {'source': 'x', 'period': cpi_period}}),
                      'nowcast': dict(view),
                      'market': dict(view, market_as_of=market_as_of, expected_bps=hike * 25)}}


FED = [fed_rec('2026-12-08T18:00:00-05:00', '2026-12-07', '2026-10-01', 0.2),
       fed_rec('2026-12-09T18:00:00-05:00', '2026-12-08', '2026-10-01', 0.3),
       fed_rec('2026-12-10T10:00:00-05:00', '2026-12-09', '2026-11-01', 0.6)]


def test_fed_implications_pending_until_next_morning():
    r = cpi.build_review(REF, frozen_record(), None, None, CONSENSUS, ACTUALS, FED, RELEASE_AT, [], [])
    fed = r['fed']
    assert fed['market_before']['market_as_of'] == '2026-12-09'
    assert fed['market_after'] is None
    assert fed['model_before']['probabilities']['hike'] == 0.3
    assert fed['model_after']['probabilities']['hike'] == 0.6
    assert fed['model_after']['cpi_period'] == '2026-11'
    assert 'fed' in r['pending']
    nxt = FED + [fed_rec('2026-12-11T10:00:00-05:00', '2026-12-10', '2026-11-01', 0.8)]
    r2 = cpi.build_review(REF, frozen_record(), None, None, CONSENSUS, ACTUALS, nxt, RELEASE_AT, [], [])
    assert r2['fed']['market_after']['market_as_of'] == '2026-12-10'
    assert r2['fed']['market_after']['probabilities']['hike'] == 0.8
    assert r2['fed']['market_after']['meeting_date'] == '2027-01-27'
    assert 'fed' not in r2['pending']


def test_fed_pending_until_model_has_the_print():
    early = [FED[0], FED[1], fed_rec('2026-12-11T10:00:00-05:00', '2026-12-10', '2026-10-01', 0.5)]
    r = cpi.build_review(REF, frozen_record(), None, None, CONSENSUS, ACTUALS, early, RELEASE_AT, [], [])
    assert r['fed']['market_after'] is not None and r['fed']['model_after'] is None
    assert 'fed' in r['pending']


# ── review with BLS detail ───────────────────────────────────────────────────

def alt(n, amp):
    return [amp if i % 2 else -amp for i in range(n)]


def line(code, name, ancestors, weight, leaf=True):
    return {'code': code, 'name': name, 'display_level': 3, 'parent': ancestors[0],
            'ancestors': list(ancestors), 'is_leaf': leaf, 'weight': weight}


def detail_inputs():
    catalog = [line('SA0', 'All items', [None], 100.0, False)]
    catalog[0]['ancestors'] = []
    catalog += [line('SA0L1E', 'All items less food and energy', ['SA0'], 80.0, False),
                line('SEHC', "Owners' equivalent rent", ['SA0L1E', 'SA0'], 26.0),
                line('SA0E', 'Energy', ['SA0'], 7.0, False),
                line('SETE', 'Motor vehicle insurance', ['SA0L1E', 'SA0'], 2.8),
                line('SEEE04', 'Smartphones', ['SA0L1E', 'SA0'], 0.3),
                line('SEXX01', 'Synthetic leaf', ['SA0L1E', 'SA0'], 0.5)]
    end = '2026-11'
    calm = alt(80, 0.1)
    sa = {'SA0': levels(calm + [0.4], end), 'SA0L1E': levels(calm + [0.3], end),
          'SEHC': levels([0.3] * 80 + [0.35], end), 'SA0E': levels(calm + [0.5], end),
          'SETE': levels(calm + [3.0], end), 'SEXX01': levels(calm + [3.0], end)}
    noisy = [0.1, -0.2, 0.15, -0.05, 0.0] * 16  # period 5, so y/y changes are not flat
    nsa = {'SEEE04': levels(noisy + [5.0], end)}
    detail = build_detail(sa, nsa, catalog, end)
    return detail, (sa, nsa)


def test_miss_by_category_uses_frozen_preview_items():
    detail, hist = detail_inputs()
    record = frozen_record()
    r = cpi.build_review(REF, record, detail, hist, CONSENSUS, ACTUALS, [], RELEASE_AT,
                         cpi.load_lines(), cpi.load_watchlist(), item_meta=META,
                         item_codes={'oer': 'SEHC', 'energy': 'SA0E'})
    rows = {m['item']: m for m in r['miss_by_category']}
    assert rows['oer']['ours_yoy'] == 3.9  # frozen preview snapshot, not a later number
    assert rows['oer']['actual_yoy'] == pytest.approx(detail['SEHC']['yoy'])
    assert rows['oer']['miss_pp'] == pytest.approx((3.9 - detail['SEHC']['yoy']) * 0.3)
    assert rows['energy']['miss_pp'] == pytest.approx((5.0 - detail['SA0E']['yoy']) * 0.1)
    assert 'other_shelter' not in rows  # residual: no BLS line
    assert 'miss_by_category' not in r['pending']
    # a later nowcast change does not touch the frozen preview
    no_preview = new_record('cpi', cpi.event_id(REF), cpi.title(REF), REF, RELEASE_AT)
    r2 = cpi.build_review(REF, no_preview, detail, hist, CONSENSUS, ACTUALS, [], RELEASE_AT,
                          [], [], item_meta=META, item_codes={'oer': 'SEHC'})
    assert r2['miss_by_category'] is None and 'miss_by_category' not in r2['pending']
    assert r2['scoreboard']['headline']['mom']['ours'] is None


def test_watchlist_codes_excluded_from_unusual():
    detail, hist = detail_inputs()
    lines = [{'code': 'SA0', 'label': 'All items'}, {'code': 'SETE', 'label': 'Motor vehicle insurance'},
             {'code': 'SAXX', 'label': 'Not in detail'}]
    watch = [{'code': 'SEEE04', 'label': 'Smartphones'}]
    r = cpi.build_review(REF, frozen_record(), detail, hist, CONSENSUS, ACTUALS, [], RELEASE_AT,
                         lines, watch, item_meta=META)
    listed = {e['code'] for k in ('core', 'core_contributors', 'core_change_contributors')
              for e in r['unusual'][k]}
    assert 'SEXX01' in {e['code'] for e in r['unusual']['core']}
    assert 'SEEE04' not in listed and 'SETE' not in listed
    # without the watchlist the smartphone line would flag
    r_open = cpi.build_review(REF, frozen_record(), detail, hist, CONSENSUS, ACTUALS, [], RELEASE_AT,
                              lines, [], item_meta=META)
    assert 'SEEE04' in {e['code'] for e in r_open['unusual']['core']}
    w = r['watchlist'][0]
    assert (w['code'], w['label'], w['sa']) == ('SEEE04', 'Smartphones', False)
    assert w['mom'] == pytest.approx(5.0) and w['m3_ann'] is None
    fixed = {f['code']: f for f in r['fixed_lines']}
    assert list(fixed) == ['SA0', 'SETE', 'SAXX']
    assert fixed['SETE']['mom'] == pytest.approx(3.0) and fixed['SETE']['weight'] == 2.8
    assert fixed['SAXX']['mom'] is None
    assert not {'fixed_lines', 'unusual', 'watchlist'} & set(r['pending'])


def test_sections_json_safe_with_nan_item():
    import json
    nan_nowcast = dict(NOWCAST, items_yoy={'oer': float('nan'), 'energy': 5.0})
    ctx = cpi.item_context(SERIES, REF, item_codes={'oer': 'SEHC', 'energy': 'SA0E'})
    p = cpi.build_preview(REF, nan_nowcast, META, ctx, CONSENSUS, [], [])
    assert p['snapshot']['items_yoy']['oer'] is None
    record = frozen_record(p)
    detail, hist = detail_inputs()
    naive = dict(fed_rec('2026-12-09T18:00:00', '2026-12-08', '2026-10-01', 0.3))
    record['review'] = cpi.build_review(REF, record, detail, hist, CONSENSUS, ACTUALS, FED + [naive],
                                        RELEASE_AT, cpi.load_lines(), cpi.load_watchlist(), item_meta=META)
    json.dumps(record, allow_nan=False)


def test_fed_implications_compare_the_same_meeting_across_a_back_to_back_fomc():
    # FOMC 2026-12-09, CPI 2026-12-10: every pre-release record is about the December meeting,
    # every post-release one about January. A cross-meeting before/after is never shown.
    dec = [fed_rec('2026-12-08T18:00:00-05:00', '2026-12-07', '2026-10-01', 0.2, meeting='2026-12-09'),
           fed_rec('2026-12-09T10:00:00-05:00', '2026-12-08', '2026-10-01', 0.3, meeting='2026-12-09')]
    jan = [fed_rec('2026-12-10T10:00:00-05:00', '2026-12-10', '2026-11-01', 0.6)]
    fed = cpi.fed_implications(dec + jan, REF, RELEASE_AT)
    assert fed['market_after']['meeting_date'] == '2027-01-27' and fed['market_before'] is None
    assert fed['model_after']['meeting_date'] == '2027-01-27' and fed['model_before'] is None
    # a pre-release record about January (the evening after the decision) is the matching before
    jan_eve = fed_rec('2026-12-09T18:00:00-05:00', '2026-12-09', '2026-10-01', 0.4)
    fed = cpi.fed_implications(dec + [jan_eve] + jan, REF, RELEASE_AT)
    assert fed['market_before']['meeting_date'] == '2027-01-27'
    assert fed['market_before']['probabilities']['hike'] == 0.4
    assert fed['model_before']['meeting_date'] == '2027-01-27'
    assert fed['model_before']['probabilities']['hike'] == 0.4
