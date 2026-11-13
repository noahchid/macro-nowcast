"""Legacy challenger replay: candidate configs, real-time inputs and paired tests."""
import numpy as np
import pandas as pd
import pytest

from inflation.backtest import legacy_challengers as lc
from inflation.backtest import release_causal_probability as rcp
from inflation.models.model_registry import build_item_configs, load_config


def test_each_run_changes_only_its_candidate_items():
    base = load_config()
    for run in lc.RUNS:
        cand = lc.run_config(base, run)
        changed = {k for k in base['items'] if base['items'][k] != cand['items'][k]}
        expected = {lc._item_spec_key(base, c['item']) for c in lc.CANDIDATES.values()
                    if c['run'] == run and c['model'] is not None}
        # A candidate identical to production (e.g. after promotion) changes nothing.
        assert changed <= expected
    assert load_config() == base  # base untouched


def test_champion_plus_keeps_champion_predictors():
    base = load_config()
    cand = lc.run_config(base, 'R1')
    before = base['items']['airfares']['model']['predictors']
    after = cand['items']['airfares']['model']['predictors']
    assert after[:len(before)] == before
    assert after[-1] == {'name': 'tsa_pax_vs_2019', 'lag': 1, 'source': 'external'}


def test_no_run_has_two_candidates_for_one_item():
    for run in lc.RUNS:
        items = [c['item'] for c in lc.CANDIDATES.values() if c['run'] == run]
        assert len(items) == len(set(items))


def test_lag_checks_point_at_primary_candidates_for_the_same_item():
    for name, cand in lc.CANDIDATES.items():
        if 'check_of' in cand:
            primary = lc.CANDIDATES[cand['check_of']]
            assert primary.get('primary') and primary['item'] == cand['item']


def _daily_frame(values, start='2020-01-01'):
    dates = pd.date_range(start, periods=len(values), freq='D')
    return pd.DataFrame({'date': dates, 'realtime_start': dates + pd.Timedelta(days=1), 'value': values})


def test_month_last_uses_only_released_values_and_mean_matches_production():
    frame = _daily_frame(np.arange(1.0, 801.0))
    cutoff = pd.Timestamp('2021-03-15')
    last = lc.daily_monthly(frame, cutoff, 'last')
    mean = lc.daily_monthly(frame, cutoff, 'mean')
    assert last.index[-1] == pd.Timestamp('2021-03-01')
    # Released strictly before the cutoff day: observation dated 2021-03-13 (released 03-14).
    assert last.iloc[-1] == float((pd.Timestamp('2021-03-13') - pd.Timestamp('2020-01-01')).days + 1)
    assert last.loc['2021-02-01'] > mean.loc['2021-02-01']


def test_tsa_features_use_complete_months_known_before_cutoff():
    days = pd.date_range('2019-01-01', '2021-06-30', freq='D')
    daily = pd.Series(np.where(days.year == 2019, 100.0, 50.0), index=days)
    feats = lc.tsa_features(daily, pd.Timestamp('2021-03-15'))
    assert feats.index[-1] == pd.Timestamp('2021-02-01')       # March incomplete
    assert feats.loc['2021-02-01', 'tsa_pax_vs_2019'] == pytest.approx(-50.0)
    assert feats.loc['2019-06-01', 'tsa_pax_vs_2019'] == pytest.approx(0.0)
    # A month ending the day before the cutoff is complete only once that day is posted.
    edge = lc.tsa_features(daily, pd.Timestamp('2021-03-31'))
    assert edge.index[-1] == pd.Timestamp('2021-02-01')
    assert lc.tsa_features(daily, pd.Timestamp('2021-04-01')).index[-1] == pd.Timestamp('2021-03-01')


def test_macro_variant_restores_the_builder():
    original = rcp.build_asof_macro
    with lc.macro_variant(energy_last=True):
        assert rcp.build_asof_macro is not original
    assert rcp.build_asof_macro is original


def test_dm_detects_a_clear_gain_and_not_noise():
    rng = np.random.default_rng(0)
    base = np.abs(rng.normal(0, 1.0, 120))
    assert lc.dm_test(base, base * 0.7)['p'] < 0.01
    noise = np.abs(rng.normal(0, 1.0, 120))
    assert lc.dm_test(noise, noise[::-1])['p'] > 0.05
    assert np.isnan(lc.dm_test(base[:5], base[:5])['p'])
    assert lc.block_bootstrap_p(base, base * 0.7) < 0.01


def test_substitution_with_unchanged_forecasts_reproduces_the_basket():
    config = load_config()
    keys = list(build_item_configs(config))
    rows = []
    for i, month in enumerate(pd.date_range('2024-01-01', periods=3, freq='MS')):
        for j, key in enumerate(keys):
            rows.append({'forecast_date': month + pd.Timedelta(days=14), 'target_month': month, 'horizon': 1,
                         'item': key, 'forecast': 1.0 + i + 0.1 * j})
    items = pd.DataFrame(rows)
    agg = lc.substituted_aggregates(items, items, 'food_home', config)
    base, cand = agg[agg.arm == 'base'].reset_index(drop=True), agg[agg.arm == 'cand'].reset_index(drop=True)
    assert np.allclose(base.headline_fc, cand.headline_fc)
    bumped = items.copy()
    bumped.loc[bumped.item == 'food_home', 'forecast'] += 1.0
    moved = lc.substituted_aggregates(items, bumped, 'food_home', config)
    moved = moved[moved.arm == 'cand'].reset_index(drop=True)
    w = build_item_configs(config)
    share = w['food_home'].weight / sum(c.weight for c in w.values())
    assert np.allclose(moved.headline_fc - base.headline_fc, share)
    assert np.allclose(moved.core_fc, base.core_fc)                 # food is outside core


def test_decision_requires_every_requirement():
    name, cand = 'x', {'item': 'medical_services'}
    good = {'n': 100, 'gain_pct': 0.1, 'dm_p_abs': 0.01, 'half1_gain_pp': 0.1, 'half2_gain_pp': 0.1,
            'years_improved': 8, 'years_eligible': 10}
    scores = {(name, p): dict(good) for p in lc.PANELS}
    aggs = {(name, p): {'headline': {'base_mae': .2, 'cand_mae': .19}, 'core': {'base_mae': .1, 'cand_mae': .1}}
            for p in lc.GATE_PANELS}
    assert lc.decide(name, cand, scores, aggs, 'causal_expanding_long')['clears']
    scores[(name, 'causal_expanding_long')]['years_improved'] = 6
    assert not lc.decide(name, cand, scores, aggs, 'causal_expanding_long')['clears']
    scores[(name, 'causal_expanding_long')]['years_improved'] = 8
    aggs[(name, 'production_frozen')]['core']['cand_mae'] = .11
    assert not lc.decide(name, cand, scores, aggs, 'causal_expanding_long')['clears']
    assert lc.decide(name, {'item': 'food_home'}, scores, aggs, 'causal_expanding_long')['clears']


def test_persistence_fill_only_touches_the_candidate_items_missing_rows():
    items = pd.DataFrame({'item': ['a', 'a', 'b'], 'forecast': [np.nan, 1.0, np.nan],
                          'persistence': [2.0, 3.0, 4.0]})
    out = lc.persistence_filled(items, 'a')
    assert out.forecast.tolist()[:2] == [2.0, 1.0]
    assert np.isnan(out.forecast.iloc[2])
    assert np.isnan(items.forecast.iloc[0])  # input untouched
