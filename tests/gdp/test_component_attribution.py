import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gdp.backtest.component_attribution import component_attribution, summarize


def fixture():
    configs = {'goods': SimpleNamespace(is_contribution=False, weight=.5),
               'inventory': SimpleNamespace(is_contribution=True, weight=9.)}
    trajectory = pd.DataFrame([dict(quarter='2025-Q1', ref_date='2025-04-20', days_to_release=10,
                                  component_forecasts=json.dumps({'goods': 4., 'inventory': 1.}),
                                  hf_adjustments=json.dumps({'goods': 1.}),
                                  bridge=3., nowcast=2.5, actual_advance=1.2)])
    quarterly = pd.DataFrame({'goods_growth': [2.], 'inventory_growth': [.2], 'gdp_growth': [1.5]},
                             index=pd.to_datetime(['2025-01-01']))
    return trajectory, quarterly, configs


def test_identity_separates_components_hf_aggregation_and_revisions():
    trajectory, quarterly, configs = fixture()
    components, ledger = component_attribution(trajectory, quarterly, configs)
    result = ledger.iloc[0]
    assert np.isclose(result.base_weighted_component_error, 1.3)
    assert np.isclose(result.hf_contribution, .5)
    assert np.isclose(result.fixed_share_aggregation_gap, -.3)
    assert np.isclose(result.revised_minus_advance, .3)
    assert np.isclose(result.bridge_error, 1.8)
    assert np.isclose(result.ensemble_blend_adjustment, -.5)
    assert np.isclose(result.ensemble_error, 1.3)
    assert result.identity_available and abs(result.identity_error) < 1e-12
    assert components.set_index('component').loc['inventory', 'coefficient'] == 1.
    assert summarize(components, ledger)['identity_unavailable'] == 0


def test_missing_forecast_does_not_turn_into_zero_or_valid_identity():
    trajectory, quarterly, configs = fixture()
    trajectory['component_forecasts'] = json.dumps({'goods': 4.})
    components, ledger = component_attribution(trajectory, quarterly, configs)
    missing = components.set_index('component').loc['inventory']
    assert not missing.forecast_available and np.isnan(missing.post_weighted_error)
    assert np.isnan(ledger.reconstructed_bridge_error.iloc[0])
    assert not ledger.identity_available.iloc[0]
    assert ledger.missing_forecasts.iloc[0] == '["inventory"]'
    assert len(components) == 2


def test_missing_actual_and_duplicate_rows_are_explicit():
    trajectory, quarterly, configs = fixture()
    components, ledger = component_attribution(trajectory, quarterly.iloc[:0], configs)
    assert not components.actual_available.any()
    assert not ledger.identity_available.any()
    with pytest.raises(ValueError, match='Duplicate'):
        component_attribution(pd.concat([trajectory, trajectory]), quarterly, configs)
