"""#41: residual tails, omitted predictors, bounded carries and basket coverage."""
import numpy as np
import pandas as pd
import pytest
from inflation.data.transforms import compute_all_residuals
from inflation.models.model_registry import build_item_configs, load_config


def source_frame(months=40, seed=0):
    config = load_config()
    rng = np.random.default_rng(seed)
    index = pd.date_range('2020-01-01', periods=months, freq='MS')
    columns = {'core_cpi_yoy', 'cpi_yoy', 'cpi_shelter_yoy', 'cpi_transport_svc_yoy'}
    for item in build_item_configs(config).values():
        if item.fred_id != 'residual':
            columns.add(item.target_col)
    for item in config['items'].values():
        spec = item.get('residual', {})
        if spec.get('parent'):
            columns.add(spec['parent'])
        columns.update(s['col'] for s in spec.get('siblings', []))
    return config, pd.DataFrame({c: 3 + rng.normal(0, 1, months) for c in sorted(columns)}, index=index)


def test_residual_tail_is_recomputed_when_history_already_exists():
    config, frame = source_frame()
    residuals = [i.target_col for i in build_item_configs(config).values() if i.fred_id == 'residual']
    fresh = compute_all_residuals(frame, config)
    assert fresh[residuals].iloc[-1].notna().all()
    # A cached frame keeps old residual history but the newest month arrives blank.
    cached = fresh.copy()
    cached.loc[cached.index[-1], residuals] = np.nan
    again = compute_all_residuals(cached, config)
    pd.testing.assert_series_equal(again[residuals].iloc[-1], fresh[residuals].iloc[-1])
    # Stale derived values are replaced when their sources are revised.
    revised = fresh.copy()
    revised[residuals] = 999.
    assert not (compute_all_residuals(revised, config)[residuals] == 999.).any().any()


def item_frame(months=60, seed=1):
    rng = np.random.default_rng(seed)
    index = pd.date_range('2015-01-01', periods=months, freq='MS')
    return pd.DataFrame({'oer_yoy': 3 + rng.normal(0, .3, months), 'wages_ahe_yoy': 4 + rng.normal(0, .5, months)},
                        index=index)


def oer_model(predictors):
    from inflation.models.item_model import ItemModel
    config = build_item_configs(load_config())['oer']
    config.predictors = predictors
    return ItemModel(config)


def test_absent_configured_predictor_is_recorded_not_silently_dropped():
    model = oer_model([{'name': '_ar1', 'lag': 1}, {'name': 'wages_ahe_yoy', 'lag': 3},
                       {'name': 'vanished_series', 'lag': 1}])
    assert model.fit(item_frame(), '2019-12-01')
    assert model.omitted_predictors == ['vanished_series']
    assert 'vanished_series_lag1' not in model.feature_cols
    assert model.summary()['omitted_predictors'] == ['vanished_series']
    complete = oer_model([{'name': '_ar1', 'lag': 1}, {'name': 'wages_ahe_yoy', 'lag': 3}])
    assert complete.fit(item_frame(), '2019-12-01') and complete.omitted_predictors == []


def test_omitted_predictor_warning_lists_items():
    from inflation.daily_update import omitted_predictor_warnings
    models = {'oer': type('M', (), {'omitted_predictors': ['vanished_series']})(),
              'rent': type('M', (), {'omitted_predictors': []})(), 'old': object()}
    assert omitted_predictor_warnings(models) == [
        'oer fitted without configured predictors: vanished_series; its specification differs from config.']


def test_exogenous_carry_is_bounded_and_records_age():
    from inflation.data.calendar import lookup
    frame = pd.DataFrame({'x': [1., 2., np.nan, np.nan, np.nan, np.nan]},
                         index=pd.date_range('2026-01-01', periods=6, freq='MS'))
    value, prov = lookup(frame, 'x', '2026-05-01', carry=True, max_months=3)
    assert value == 2. and prov['status'] == 'carried' and prov['carry_months'] == 3
    value, prov = lookup(frame, 'x', '2026-06-01', carry=True, max_months=3)
    assert np.isnan(value) and prov['status'] == 'stale' and prov['source_month'] == '2026-02'
    assert prov['carry_months'] == 4
    # Unbounded callers keep the old behaviour; exact observations are untouched.
    assert lookup(frame, 'x', '2026-06-01', carry=True)[0] == 2.
    assert lookup(frame, 'x', '2026-02-01', carry=True, max_months=0) == (2., {'required_month': '2026-02',
                                                                               'source_month': '2026-02',
                                                                               'status': 'observed'})


def test_item_features_use_configured_carry_limit():
    model = oer_model([{'name': '_ar1', 'lag': 1}, {'name': 'wages_ahe_yoy', 'lag': 0},
                       {'name': 'ppi', 'lag': 0, 'max_carry_months': 1}])
    frame = item_frame().assign(ppi=1.)
    frame.loc[frame.index[-3]:, ['wages_ahe_yoy', 'ppi']] = np.nan
    target = frame.index[-1]
    features = model.forecast_features(frame, target)
    assert features['wages_ahe_yoy_lag0'] == frame.wages_ahe_yoy.dropna().iloc[-1]   # 3 months: default limit
    assert np.isnan(features['ppi_lag0'])                                            # 3 > 1
    assert model.last_feature_provenance['ppi_lag0']['status'] == 'stale'


def aggregator():
    from inflation.models.aggregator import Aggregator
    config = load_config()
    return Aggregator(build_item_configs(config), config.get('groups', {})), build_item_configs(config)


def test_points_and_samples_use_the_same_items_and_coverage_is_reported():
    agg, items = aggregator()
    points = {k: 2.0 for k in items}
    missing = 'rent'
    points[missing] = np.nan
    samples = {k: np.full(50, v) for k, v in points.items()}
    assert agg.headline(points) == pytest.approx(2.0)
    draws = agg.aggregate_samples(samples, include_energy=True)
    assert np.isfinite(draws).all() and draws == pytest.approx(2.0)
    coverage = agg.coverage(points)
    total = sum(i.weight for i in items.values())
    assert coverage['headline']['missing'] == [missing]
    assert coverage['headline']['weight_share'] == pytest.approx(1 - items[missing].weight / total)
    assert coverage['core']['missing'] == [missing]
    full = agg.coverage({k: 2.0 for k in items})
    assert full['headline'] == {'weight_share': 1.0, 'missing': []}


def test_basket_coverage_warning():
    from inflation.daily_update import coverage_warnings
    assert coverage_warnings({'headline': {'weight_share': 1.0, 'missing': []},
                              'core': {'weight_share': 1.0, 'missing': []}}) == []
    got = coverage_warnings({'headline': {'weight_share': .925, 'missing': ['rent']},
                             'core': {'weight_share': .9, 'missing': ['rent']}})
    assert got == ['Headline basket missing rent (92.5% of weight covered); remaining items renormalized.',
                   'Core basket missing rent (90.0% of weight covered); remaining items renormalized.']


def test_item_with_unusable_model_inputs_falls_back_to_persistence_visibly():
    from inflation.models.aggregator import Aggregator
    from inflation.models.item_model import ItemConfig, ItemModel
    from inflation.nowcast.daily_engine import DailyNowcastEngine
    def make(key, value):
        model = ItemModel(ItemConfig(key, key, 'TEST', 1., 'core_goods', key + '_yoy', 'multivariate',
                                     predictors=[{'name': '_ar1', 'lag': 1}]))
        model.model = object()
        model.predict_value = lambda features: value
        return model
    models = {'a': make('a', np.nan), 'b': make('b', 5.0)}   # a: inputs stale -> NaN
    engine = DailyNowcastEngine(models, Aggregator({k: m.config for k, m in models.items()},
                                                   {'core_goods': list(models)}), {}, {})
    index = pd.date_range('2025-01-01', '2026-07-01', freq='MS')
    macro = pd.DataFrame({'a_yoy': -2.0, 'b_yoy': 3.0, 'cpi_yoy': 2.5, 'core_cpi_yoy': 2.5}, index=index)
    result = engine.compute_nowcast(macro, pd.DataFrame(), pd.DataFrame(), pd.Timestamp('2026-08-20'),
                                    compute_intervals=False)
    assert result.item_nowcasts['a'] == -2.0          # own last rate, not the basket average
    assert result.item_fallbacks == {'a': 'model_inputs_missing'}
    assert result.basket_coverage['headline']['missing'] == []
    detail = result.feature_provenance['a']['2026-08']
    assert detail['persistence']['source_month'] == '2026-07' and detail['reason'] == 'model_inputs_missing'


def test_item_fallback_warning():
    from inflation.daily_update import fallback_warnings
    assert fallback_warnings({}) == []
    assert fallback_warnings({'used_vehicles': 'model_inputs_missing'}) == [
        'used_vehicles model inputs unavailable for the target month; its last observed rate is used.']
