import copy

import numpy as np
import pandas as pd
import pytest

from inflation.backtest.index_basket_validation import (
    CANDIDATE, catalog, link_ratio, partition_masses, reconstruct, select_release,
)
from inflation.backtest.index_basket_forecasts import aggregate_forecast
from inflation.models.model_registry import build_item_configs, load_config


@pytest.fixture
def setup():
    config = load_config(CANDIDATE)
    weights = {k:v.weight for k,v in build_item_configs(config).items() if v.fred_id != 'residual'}
    weights.update({k:s['weight'] for k,s in config['partitions'].items() if k != 'headline'})
    releases = [dict(effective='2024-01-01',base='2023-12-01',available_at='2024-02-13T08:30:00-05:00',weights=weights),
                dict(effective='2025-01-01',base='2024-12-01',available_at='2025-02-12T08:30:00-05:00',weights=weights.copy())]
    releases[1]['weights']['food_home'] += .01
    releases[1]['weights']['energy'] -= .01
    levels = pd.DataFrame(100.,index=pd.date_range('2023-12-01','2025-12-01',freq='MS'),columns=[*weights,'headline','core'])
    return config,releases,levels


def test_publication_time_and_effective_month_both_required(setup):
    _, releases, _ = setup
    assert select_release(releases,'2025-01-01','2025-02-12T08:29:59-05:00') is releases[0]
    assert select_release(releases,'2025-01-01','2025-02-12T08:30:00-05:00') is releases[1]
    assert select_release(releases,'2024-12-01','2025-03-01T00:00:00Z') is releases[0]
    with pytest.raises(ValueError,match='No published'):
        select_release(releases,'2024-01-01','2024-02-12T00:00:00Z')
    with pytest.raises(ValueError,match='timezone'):
        select_release(releases,'2025-01-01','2025-02-15')


def test_annual_chain_has_no_reweighting_level_jump(setup):
    config,releases,levels = setup
    levels.loc['2024-06-01':,'food_home'] = 120.
    levels.loc['2025-01-01':,'food_home'] = 132.
    result = reconstruct(levels,releases,config,'2026-01-01T00:00:00Z')
    first = 1 + releases[0]['weights']['food_home']*.2
    second = 1 + releases[1]['weights']['food_home']*.1
    assert result.loc['2025-01-01','headline_index'] == pytest.approx(100*first*second)
    # January YoY straddles a weight update and requires BOTH segments.
    assert result.loc['2025-01-01','headline'] == pytest.approx(100*(first*second-1))


def test_missing_component_is_not_renormalized_and_later_month_recovers(setup):
    config,releases,levels = setup
    levels.loc['2024-04-01','rent'] = np.nan
    result = reconstruct(levels,releases,config,'2026-01-01T00:00:00Z')
    assert np.isnan(result.loc['2024-04-01','headline_index'])
    assert result.loc['2024-05-01','headline_index'] == pytest.approx(100.)
    with pytest.raises(ValueError):
        link_ratio(pd.Series({'a':np.nan,'b':1}),pd.Series({'a':1,'b':1}),['a','b'])


def test_residual_is_an_index_mass_not_weighted_yoy_and_must_be_positive(setup):
    config,releases,levels = setup
    levels.loc['2024-05-01','oer'] = 102.
    masses,weights = partition_masses(levels,releases[0],config)
    expected = weights['shelter'] - weights['oer']*1.02 - weights['rent']
    assert masses.loc['2024-05-01','other_shelter'] == pytest.approx(expected)
    levels.loc['2024-05-01','oer'] = 200.
    masses,_ = partition_masses(levels,releases[0],config)
    with pytest.raises(ValueError):
        link_ratio(masses.loc['2024-05-01'],masses.loc['2023-12-01'],['other_shelter'])


def test_partition_order_does_not_affect_index_residuals(setup):
    config,releases,levels = setup
    reverse = copy.deepcopy(config)
    reverse['partitions'] = dict(reversed(list(config['partitions'].items())))
    a,_ = partition_masses(levels,releases[0],config)
    b,_ = partition_masses(levels,releases[0],reverse)
    pd.testing.assert_frame_equal(a.sort_index(axis=1),b.sort_index(axis=1))


def test_forecast_points_and_draws_share_map_and_do_not_read_future_actuals(setup):
    config,releases,levels = setup
    history = reconstruct(levels,releases,config,'2025-01-31T23:00:00-05:00')
    points = {k:0. for k in build_item_configs(config)}
    points['food_home'] = 10.
    args = dict(date='2025-02-01',origin='2025-01-01',asof='2025-01-31T23:00:00-05:00',levels=levels,history=history,releases=releases,config=config,target='headline')
    expected = releases[0]['weights']['food_home']*10
    assert aggregate_forecast(points,**args) == pytest.approx(expected)
    draws = {k:np.repeat(v,3) for k,v in points.items()}
    np.testing.assert_allclose(aggregate_forecast(draws,**args),expected)
    levels.loc['2025-02-01':] = 99999.
    assert aggregate_forecast(points,**args) == pytest.approx(expected)
    points.pop('rent')
    with pytest.raises(KeyError):
        aggregate_forecast(points,**args)


def test_core_excludes_food_energy_in_index_map(setup):
    config,releases,levels = setup
    history = reconstruct(levels,releases,config,'2026-01-01T00:00:00Z')
    points = {k:0. for k in build_item_configs(config)}
    points.update(food_home=90.,food_away=50.,energy=-70.)
    assert aggregate_forecast(points,'2025-02-01','2025-01-01','2025-02-28T00:00:00Z',levels,history,releases,config,'core') == pytest.approx(0.)


def test_archived_catalog_has_independent_evidence_and_expected_2024_cells():
    releases = catalog()
    assert len(releases) == 14
    weight = next(r for r in releases if r['effective'] == '2025-01-01')
    assert weight['weights']['goods'] == pytest.approx(.19388)
    assert weight['weights']['services'] == pytest.approx(.60705)
    assert len(weight['evidence']) == 16
    assert pd.Timestamp(weight['available_at']) == pd.Timestamp('2025-02-12T13:30:00Z')
