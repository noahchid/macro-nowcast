import random

import numpy as np
import pandas as pd
import pytest

from desk.cpi_detail import build_detail, line_metrics, unusual_moves

MONTH = '2026-10'


def index_from_moms(moms, end=MONTH, skip=()):
    """Level series (base 100) whose m/m changes (percent) are ``moms``; last obs at ``end``."""
    idx = pd.period_range(end=end, periods=len(moms) + 1, freq='M')
    vals = [100.0]
    for m in moms:
        vals.append(vals[-1] * (1 + m / 100))
    s = pd.Series(vals, index=idx.to_timestamp())
    return s.drop([pd.Period(p, 'M').to_timestamp() for p in skip])


def alt(n, amp):
    return [amp if i % 2 else -amp for i in range(n)]


def line(code, name, parent=None, ancestors=(), weight=1.0, leaf=True):
    return {'code': code, 'name': name, 'display_level': 3, 'parent': parent,
            'ancestors': list(ancestors), 'is_leaf': leaf, 'weight': weight}


def core_root(weight=80.0):
    return line('SA0L1E', 'All items less food and energy', 'SA0', ['SA0'], weight, False)


def run(lines, series, month=MONTH, exclude=frozenset(), nsa=None):
    cat = [core_root()] + lines
    sa = {'SA0L1E': index_from_moms(alt(80, 0.1))}
    sa.update(series)
    detail = build_detail(sa, nsa or {}, cat, month)
    return unusual_moves(detail, sa, nsa or {}, month, set(exclude))


def codes(lst):
    return [e['code'] for e in lst]


def test_steady_small_core_line_flags_on_modest_move():
    s = index_from_moms(alt(79, 0.1) + [0.6])
    out = run([line('SEEE02', 'Small steady', 'SAE', ['SAE'], 0.05)], {'SEEE02': s})
    assert codes(out['core']) == ['SEEE02']
    e = out['core'][0]
    assert e['z'] == pytest.approx(0.6 / (1.4826 * 0.1), rel=1e-3)
    assert e['mom'] == pytest.approx(0.6) and e['sa'] is True and e['parent_name'] is None


def test_volatile_line_needs_large_move():
    s = index_from_moms(alt(79, 3.0) + [4.0])
    out = run([line('SEEE03', 'Volatile', 'SAE', ['SAE'], 1.0)], {'SEEE03': s})
    assert out['core'] == []
    s2 = index_from_moms(alt(79, 3.0) + [14.0])
    assert codes(run([line('SEEE03', 'Volatile', 'SAE', ['SAE'], 1.0)], {'SEEE03': s2})['core']) == ['SEEE03']


def test_lettuce_like_food_line_never_in_core_list():
    for w, expect in ((0.4, ['SEFL01']), (0.1, [])):
        s = index_from_moms(alt(79, 1.0) + [6.0])
        out = run([line('SEFL01', 'Lettuce', 'SAF1', ['SAF1', 'SAF'], w)], {'SEFL01': s})
        assert out['core'] == [] and codes(out['core_contributors']) == []
        assert codes(out['outside_core']) == expect


def test_outside_core_needs_contribution_floor():
    s = index_from_moms(alt(79, 1.0) + [6.0])  # z about 4.05
    out = run([line('SEFL01', 'Lettuce', 'SAF1', ['SAF1', 'SAF'], 0.08)], {'SEFL01': s})
    assert out['outside_core'] == []  # 0.08 * 6 = 0.48 bp
    out = run([line('SEFL01', 'Lettuce', 'SAF1', ['SAF1', 'SAF'], 0.5)], {'SEFL01': s})
    e = out['outside_core'][0]
    assert e['contrib_bp'] == pytest.approx(3.0, rel=1e-3) and e['contrib_core_bp'] is None


def test_excluded_codes_not_listed():
    s = index_from_moms(alt(79, 0.1) + [0.6])
    lines = [line('SEEE02', 'Small steady', 'SAE', ['SAE'], 0.05)]
    assert codes(run(lines, {'SEEE02': s}, exclude={'SEEE02'})['core']) == []
    out = run(lines, {'SEEE02': s})
    for key in out:  # aggregates that are ancestors of everything never appear
        assert not {'SA0', 'SA0L1E'} & set(codes(out[key]))
    out = run(lines, {'SEEE02': s}, exclude={'SEEE02'})
    assert all('SEEE02' not in codes(v) for v in out.values())


def test_hierarchy_keeps_child_with_parent_name():
    s = index_from_moms(alt(79, 0.1) + [0.6])
    lines = [line('SEP0', 'Parent item', 'SAP', ['SAP', 'SA0L1E', 'SA0'], 5.0),
             line('SSP1', 'Child item', 'SEP0', ['SEP0', 'SAP', 'SA0L1E', 'SA0'], 1.0)]
    out = run(lines, {'SEP0': s, 'SSP1': s})
    assert codes(out['core']) == ['SSP1']
    assert out['core'][0]['parent_name'] == 'Parent item'


def moms_with(tail, early=None, n=80):
    m = [v + 0.01 * (i % 7) for i, v in enumerate(alt(n - len(tail), 0.1))]
    for i, v in (early or {}).items():  # i counted from the start of the list
        m[i] = v
    return m[:n - len(tail)] + tail


def note_for(moms):
    s = index_from_moms(moms)
    out = run([line('SEEE02', 'Small steady', 'SAE', ['SAE'], 0.05)], {'SEEE02': s})
    assert codes(out['core']) == ['SEEE02']
    return out['core'][0]['note']


def test_note_largest_rise_since_and_first_decline():
    # moms[i] is the change into period (MONTH - 79 + i); pick i so that period is 2023-04
    i = (pd.Period('2023-04', 'M') - (pd.Period(MONTH, 'M') - 79)).n
    assert note_for(moms_with([0.6], {i: 0.8})) == 'largest rise since 2023-04'
    assert note_for(moms_with([0.6], {i: 0.5})) == 'largest rise on record'
    j = (pd.Period('2024-02', 'M') - (pd.Period(MONTH, 'M') - 79)).n
    assert note_for(moms_with([-0.6], {j: -0.7})) == 'largest decline since 2024-02'
    assert note_for(moms_with([-0.6])) == 'largest decline on record'
    # flip after 7 straight rises takes precedence over "largest decline since"
    assert note_for(moms_with([-0.1] + [0.1] * 7 + [-0.6], {j: -0.7})) == 'first decline in 7 months'
    assert note_for(moms_with([0.1] + [-0.1] * 7 + [0.6], {i: 0.8})) == 'first rise in 7 months'
    # only 5 straight rises is not enough for the flip note
    assert note_for(moms_with([-0.1] + [0.1] * 5 + [-0.6], {j: -0.7})) == 'largest decline since 2024-02'


def test_nsa_line_metrics_labeled():
    rng = random.Random(1)
    seas = [0.5, 0.3, -0.2, 0.1, 0.0, -0.4, 0.2, 0.3, -0.1, 0.4, -0.3, 0.2]
    moms = [seas[(i + 1) % 12] + rng.uniform(-0.2, 0.2) for i in range(79)]
    moms.append(seas[(79 + 1) % 12] + 1.5)
    s = index_from_moms(moms)
    m = line_metrics(s, MONTH, 0.4, sa=False)
    assert m['sa'] is False and m['m3_ann'] is None
    assert m['mom'] == pytest.approx(moms[-1], rel=1e-6)
    assert m['yoy'] == pytest.approx((s.iloc[-1] / s.iloc[-13] - 1) * 100)
    assert m['contrib_bp'] == pytest.approx(0.4 * moms[-1])
    cat = [core_root(), line('SEEE04', 'Smartphones', 'SEEE', ['SEEE'], 0.4)]
    detail = build_detail({}, {'SEEE04': s}, cat, MONTH)
    assert detail['SEEE04']['sa'] is False and detail['SEEE04']['core'] is True
    out = unusual_moves(detail, {}, {'SEEE04': s}, MONTH, set())
    assert codes(out['core']) == ['SEEE04'] and out['core'][0]['sa'] is False


def test_sa_preferred_and_short_history_none():
    s = index_from_moms(alt(30, 0.1))
    assert line_metrics(s.iloc[-13:], MONTH, 1.0, True) is None
    m = line_metrics(s, MONTH, 1.0, True)
    assert m['sa'] is True and m['m3_ann'] is not None and m['prev_mom'] == pytest.approx(-0.1)
    cat = [line('SEEE02', 'x', 'SAE', ['SAE'], 1.0)]
    assert build_detail({'SEEE02': s}, {'SEEE02': s * 2}, cat, MONTH)['SEEE02']['sa'] is True


def test_covid_window_excluded():
    month = '2024-06'
    rng = random.Random(7)
    moms = [rng.uniform(-0.3, 0.5) for _ in range(79)] + [1.2]
    periods = pd.period_range(end=month, periods=80, freq='M')  # period of each mom
    covid = [i for i, p in enumerate(periods) if pd.Period('2020-04', 'M') <= p <= pd.Period('2020-12', 'M')]
    assert len(covid) == 9
    for i in covid:
        moms[i] = 4.0
    s = index_from_moms(moms, end=month)
    win = [moms[i] for i, p in enumerate(periods)
           if pd.Period(month, 'M') - 60 <= p < pd.Period(month, 'M') and i not in covid]
    med = np.median(win)
    mad = np.median(np.abs(np.array(win) - med))
    expected = (1.2 - med) / (1.4826 * mad)
    cat = [core_root(), line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)]
    detail = build_detail({'SEEE02': s}, {}, cat, month)
    z = unusual_moves(detail, {'SEEE02': s}, {}, month, set())
    entries = z['core_contributors'] + z['core']
    got = [e for e in entries if e['code'] == 'SEEE02'][0]['z']
    assert got == pytest.approx(expected, rel=1e-6)


def test_too_little_history_skipped():
    s = index_from_moms(alt(29, 0.1) + [0.6])
    out = run([line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)], {'SEEE02': s})
    assert out['core'] == []


def test_missing_october_2025_gap():
    s = index_from_moms(alt(79, 0.1) + [0.6], end='2026-01', skip=['2025-10'])
    m = line_metrics(s, '2025-11', 1.0, True)
    assert m['mom'] is None and m['contrib_bp'] is None and m['yoy'] is not None
    m = line_metrics(s, '2025-12', 1.0, True)
    assert m['mom'] is not None and m['prev_mom'] is None
    m = line_metrics(s, '2026-01', 1.0, True)
    assert m['mom'] == pytest.approx(0.6) and m['prev_mom'] is not None
    # z window skips the months that have no m/m (Oct and Nov 2025) without raising
    out = run([line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)], {'SEEE02': s}, month='2026-01')
    assert codes(out['core']) == ['SEEE02']
    out = run([line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)], {'SEEE02': s}, month='2025-11')
    assert out['core'] == [] and out['core_contributors'] == []


def test_contributors_and_none_weights():
    big = index_from_moms(alt(79, 0.1) + [0.5])
    small = index_from_moms(alt(79, 0.1) + [0.1])
    lines = [line('SEEE01', 'Big', 'SAE', ['SAE'], 8.0), line('SEEE02', 'Small', 'SAE', ['SAE'], 1.0),
             line('SEEE03', 'NoWeight', 'SAE', ['SAE'], None)]
    out = run(lines, {'SEEE01': big, 'SEEE02': small, 'SEEE03': big})
    assert codes(out['core_contributors']) == ['SEEE01', 'SEEE02']
    assert out['core_contributors'][0]['contrib_core_bp'] == pytest.approx(8.0 / 80.0 * 0.5 * 100)
    # last month Big was -0.1 (bp -10), now +0.5 (bp 50): change 60
    assert codes(out['core_change_contributors'])[0] == 'SEEE01'
    assert 'SEEE03' not in codes(out['core_contributors']) + codes(out['core_change_contributors'])
    assert 'SEEE03' in codes(out['core'])  # z flags need no weight


def test_only_leaf_lines_appear_in_any_list():
    s = index_from_moms(alt(79, 0.1) + [0.9])
    lines = [line('SAH', 'Housing', 'SA0', ['SA0'], 40.0, False),
             line('SAT', 'Transportation', 'SA0', ['SA0'], 15.0, False),
             line('SAS', 'Services less energy services', 'SA0', ['SA0'], 60.0, False),
             line('SA0L5', 'All items less food', 'SA0', ['SA0'], 90.0, False),
             line('SEHA', 'Rent', 'SAH', ['SAH', 'SA0'], 7.0),
             line('SETA', 'Used cars', 'SAT', ['SAT', 'SA0'], 2.0)]
    series = {c: s for c in ('SAH', 'SAT', 'SAS', 'SA0L5', 'SEHA', 'SETA')}
    out = run(lines, series)
    for key in ('core', 'core_contributors', 'core_change_contributors', 'outside_core'):
        assert not {'SAH', 'SAT', 'SAS', 'SA0L5'} & set(codes(out[key]))
    assert set(codes(out['core_contributors'])) == {'SEHA', 'SETA'}


def test_leaves_fill_contributor_lists_to_five():
    lines = [line(f'SEEE{i}', f'L{i}', 'SAE', ['SAE'], float(i + 1)) for i in range(7)]
    series = {f'SEEE{i}': index_from_moms(alt(79, 0.1) + [0.1 + 0.05 * i]) for i in range(7)}
    out = run(lines, series)
    assert codes(out['core_contributors']) == ['SEEE6', 'SEEE5', 'SEEE4', 'SEEE3', 'SEEE2']
    assert len(out['core_change_contributors']) == 5


def hist_with_early(base, amp, tail, early_at=None, early=None):
    m = [base + (amp if i % 2 else -amp) for i in range(79)]
    if early_at:
        i = (pd.Period(early_at, 'M') - (pd.Period(MONTH, 'M') - 79)).n
        m[i] = early
    return index_from_moms(m + [tail])


def note_hist(*a, **k):
    out = run([line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)], {'SEEE02': hist_with_early(*a, **k)})
    assert codes(out['core']) == ['SEEE02']
    return out['core'][0]['note']


def test_note_direction_follows_surprise_not_sign():
    # steady +0.4 line printing +0.1 is a down-surprise
    assert note_hist(0.4, 0.05, 0.1, '2023-04', 0.05) == 'smallest rise since 2023-04'
    assert note_hist(0.4, 0.05, 0.1) == 'smallest rise on record'
    # steady -0.4 line printing -0.1 is an up-surprise
    assert note_hist(-0.4, 0.05, -0.1, '2023-04', -0.05) == 'smallest decline since 2023-04'
    assert note_hist(-0.4, 0.05, -0.1) == 'smallest decline on record'
    # zero prints
    assert note_hist(0.4, 0.05, 0.0, '2023-04', -0.1) == 'lowest since 2023-04'
    assert note_hist(0.4, 0.05, 0.0) == 'lowest on record'
    assert note_hist(-0.4, 0.05, 0.0, '2023-04', 0.1) == 'highest since 2023-04'
    assert note_hist(-0.4, 0.05, 0.0) == 'highest on record'


def test_flip_note_needs_exactly_six():
    assert note_for(moms_with([-0.1] + [0.1] * 6 + [-0.6])) == 'first decline in 6 months'
    assert note_for(moms_with([0.1] + [-0.1] * 6 + [0.6])) == 'first rise in 6 months'


def test_core_threshold_both_sides():
    scale = 1.4826 * 0.1
    lo = index_from_moms(alt(79, 0.1) + [2.9 * scale])
    hi = index_from_moms(alt(79, 0.1) + [3.1 * scale])
    ln = [line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)]
    assert run(ln, {'SEEE02': lo})['core'] == []
    assert codes(run(ln, {'SEEE02': hi})['core']) == ['SEEE02']


def test_outside_z_and_floor_both_sides():
    scale = 1.4826
    ln = lambda w: [line('SEFL01', 'Lettuce', 'SAF1', ['SAF1', 'SAF'], w)]  # noqa: E731
    z35 = index_from_moms(alt(79, 1.0) + [3.5 * scale])
    assert run(ln(5.0), {'SEFL01': z35})['outside_core'] == []
    s = index_from_moms(alt(79, 1.0) + [6.0])  # z about 4.05
    assert run(ln(1.9 / 6), {'SEFL01': s})['outside_core'] == []
    assert codes(run(ln(2.1 / 6), {'SEFL01': s})['outside_core']) == ['SEFL01']


def test_usable_months_35_vs_36():
    ln = [line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)]
    ok = index_from_moms(alt(36, 0.1) + [0.6])     # 36 usable months before the target
    short = index_from_moms(alt(35, 0.1) + [0.6])  # 35
    assert codes(run(ln, {'SEEE02': ok})['core']) == ['SEEE02']
    assert run(ln, {'SEEE02': short})['core'] == []


def test_caps_ten_core_five_outside():
    s = index_from_moms(alt(79, 0.1) + [0.6])
    lines = [line(f'SEEE{i:02d}', f'C{i}', 'SAE', ['SAE'], 0.05) for i in range(11)]
    out = run(lines, {l['code']: s for l in lines})
    assert len(out['core']) == 10
    big = index_from_moms(alt(79, 1.0) + [6.0])
    fl = [line(f'SEF{i:02d}', f'F{i}', 'SAF1', ['SAF1', 'SAF'], 0.5) for i in range(6)]
    out = run(fl, {l['code']: big for l in fl})
    assert len(out['outside_core']) == 5


def test_constant_history_skipped():
    s = index_from_moms([0.2] * 79 + [0.9])
    assert run([line('SEEE02', 'x', 'SAE', ['SAE'], 0.05)], {'SEEE02': s})['core'] == []


def test_nsa_scored_on_yoy_change_not_mom():
    from desk.cpi_detail import _quantity, _score
    rng = random.Random(3)
    periods = pd.period_range(end=MONTH, periods=80, freq='M')
    moms = [(3.0 if p.month == pd.Period(MONTH, 'M').month else 0.0) + rng.uniform(-0.1, 0.1) for p in periods]
    s = index_from_moms(moms)
    assert abs(_score(_quantity(s, MONTH, True), MONTH)[0]) >= 3  # seasonal spike looks huge as m/m
    assert abs(_score(_quantity(s, MONTH, False), MONTH)[0]) < 3
    cat = [core_root(), line('SEEE04', 'Smartphones', 'SEEE', ['SEEE'], 0.4)]
    detail = build_detail({}, {'SEEE04': s}, cat, MONTH)
    out = unusual_moves(detail, {}, {'SEEE04': s}, MONTH, set())
    assert out['core'] == []
