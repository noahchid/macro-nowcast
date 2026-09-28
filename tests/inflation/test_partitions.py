import copy

import numpy as np
import pandas as pd
import pytest

from inflation.data.partitions import compute_partition_residuals, validate_partitions
from inflation.data.transforms import compute_all_residuals
from inflation.data.fred_fetcher import _collect_fred_series
from inflation.models.model_registry import build_item_configs, load_config
from inflation.models.aggregator import Aggregator
from shared.paths import ROOT


def config():
    return load_config(ROOT/'src/inflation/config/cpi_items_reconciled.yaml')


def frame(c):
    columns = {item.target_col for item in build_item_configs(c).values()}
    columns |= {spec['parent_col'] for spec in c['partitions'].values()}
    return pd.DataFrame(2., index=pd.date_range('2026-01-01', periods=3, freq='MS'), columns=sorted(columns))


def test_partition_covers_each_active_item_and_reconciles_independent_parents():
    c = config()
    items = validate_partitions(c)
    assert len(items) == 16 and sum(i.weight for i in items.values()) == pytest.approx(1.)
    data = frame(c)
    data['cpi_transport_svc_yoy'] = [3., 4., 5.]
    data['cpi_airfares_yoy'] = [-8., 20., 4.]
    data['cpi_core_goods_yoy'] = [-1., 0., 3.]
    data['cpi_core_services_yoy'] = [3., 4., 5.]
    result = compute_all_residuals(data, c)
    agg = Aggregator(items, c['groups'])
    for date, row in result.iterrows():
        points = {k: row[i.target_col] for k, i in items.items()}
        expected = .19388*row.cpi_core_goods_yoy + .60705*row.cpi_core_services_yoy + .08043*2 + .05648*2 + .06216*2
        assert agg.headline(points) == pytest.approx(expected)
        assert agg.core(points) == pytest.approx((.19388*row.cpi_core_goods_yoy+.60705*row.cpi_core_services_yoy)/.80093)
        assert .05387*points['transport_services']+.00918*points['airfares'] == pytest.approx(.06305*row.cpi_transport_svc_yoy)


def test_partition_residuals_ignore_cached_targets_and_configuration_order():
    c = config(); data = frame(c)
    data['other_services_yoy'] = [999., np.nan, -999.]
    data['other_core_goods_yoy'] = -500.
    a = compute_partition_residuals(data, c)
    reverse = copy.deepcopy(c)
    reverse['partitions'] = dict(reversed(list(c['partitions'].items())))
    reverse['items'] = dict(reversed(list(c['items'].items())))
    b = compute_partition_residuals(data, reverse)
    pd.testing.assert_frame_equal(a.sort_index(axis=1), b.sort_index(axis=1))
    np.testing.assert_allclose(a.other_services_yoy, 2.)
    np.testing.assert_allclose(a.other_core_goods_yoy, 2.)


def test_missing_anchor_is_not_replaced_with_cached_residual_or_zero():
    c = config(); data = frame(c)
    data.loc[data.index[-1], 'cpi_core_goods_yoy'] = np.nan
    data['other_core_goods_yoy'] = 100.
    result = compute_partition_residuals(data, c)
    assert np.isnan(result.iloc[-1].other_core_goods_yoy)
    np.testing.assert_allclose(result.other_services_yoy, 2.)
    result = compute_partition_residuals(data.drop(columns='cpi_tuition_yoy'), c)
    assert result.other_services_yoy.isna().all()


@pytest.mark.parametrize('case', ['weight', 'duplicate', 'cycle', 'unreachable', 'missing_item'])
def test_invalid_partition_rejected(case):
    c = config()
    if case == 'weight': c['items']['oer']['weight'] += .01
    elif case == 'duplicate': c['partitions']['shelter']['children'].append('oer')
    elif case == 'cycle': c['partitions']['shelter']['children'].append('headline')
    elif case == 'unreachable': c['partitions']['extra'] = copy.deepcopy(c['partitions']['goods'])
    else: c['partitions']['goods']['children'].remove('apparel')
    with pytest.raises(ValueError): validate_partitions(c)


def test_sources_are_distinct_and_live_default_remains_unchanged():
    c = config(); monthly, _ = _collect_fred_series(c)
    assert monthly['cpi_apparel_total'] == 'CPIAPPSL'
    assert monthly['cpi_tuition'] == 'CUSR0000SEEB'
    assert monthly['cpi_core_goods'] == 'CUSR0000SACL1E'
    assert monthly['cpi_core_services'] == 'CUSR0000SASLE'
    assert 'mv_insurance' not in build_item_configs(c)
    assert 'residual_policy' not in load_config()['meta']


def test_research_basket_cannot_overwrite_production_calibration(tmp_path):
    from inflation.backtest.walk_forward import save_backtest_results
    data = pd.DataFrame({'basket_version': ['cpi_partition_2024_v1']})
    target = tmp_path/'results.csv'
    with pytest.raises(ValueError, match='Research CPI baskets'):
        save_backtest_results(data, target)
    assert not target.exists()


@pytest.mark.parametrize('target', ['headline', 'core'])
def test_production_error_loader_excludes_candidate_basket(tmp_path, target):
    from inflation.models.aggregator import CORE_DEFINITION
    from inflation.nowcast.calibration_store import load_error_frame
    path = tmp_path/'candidate.csv'
    pd.DataFrame([dict(train_end='2025-01-01', forecast_date='2025-02-01', horizon=1,
                       predicted_headline=2., actual_headline=3., predicted_core=2., actual_core=3.,
                       core_definition=CORE_DEFINITION, basket_version='cpi_partition_2024_v1')]).to_csv(path, index=False)
    assert load_error_frame(target, path, tmp_path/'missing.csv').empty
