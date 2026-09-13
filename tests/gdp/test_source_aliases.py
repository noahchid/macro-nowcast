import numpy as np
import pandas as pd
import pytest

from gdp.data.source_contracts import canonicalize_columns, require_current_source_contract
from gdp.data.fred_fetcher import _load_config, _collect_fred_series
from gdp.training import training_signature


def test_alias_migration_preserves_values_order_and_does_not_duplicate_predictors():
    old = pd.DataFrame({'mfg_inventories': [1., 2.], 'mfg_inventories_mom': [np.nan, 100.],
                        'ism_manufacturing': [12000., 12100.], 'cap_goods_shipments': [80., 81.]})
    result = canonicalize_columns(old)
    assert list(result) == ['mfg_sales', 'mfg_sales_mom', 'mfg_employment', 'core_capital_goods_orders']
    np.testing.assert_equal(result.to_numpy(), old.to_numpy())
    pd.testing.assert_frame_equal(canonicalize_columns(result), result)
    assert 'mfg_inventories' in old


def test_equivalent_aliases_coalesce_only_missing_and_conflicts_fail():
    frame = pd.DataFrame({'mfg_sales': [np.nan, 2., 3.], 'mfg_inventories': [1., 2., np.nan]})
    result = canonicalize_columns(frame)
    assert result.mfg_sales.tolist() == [1., 2., 3.]
    assert len(result.columns) == 1
    frame.loc[1, 'mfg_sales'] = 99.
    with pytest.raises(ValueError, match='Conflicting GDP source aliases'):
        canonicalize_columns(frame)


def test_config_names_have_their_actual_source_identity_and_require_refit():
    config = _load_config()
    series = _collect_fred_series(config)
    assert series['mfg_sales'] == 'MNFCTRSMSA'
    assert series['core_capital_goods_orders'] == 'NEWORDER'
    assert series['mfg_employment'] == 'MANEMP'
    assert not {'mfg_inventories', 'ism_manufacturing', 'cap_goods_shipments'} & series.keys()
    require_current_source_contract(config)
    with pytest.raises(ValueError, match='refit'):
        require_current_source_contract({'meta': {}})
    metadata = dict(policy='x',train_start='2005-01-01',train_end='2025-10-01',monthly_through='2025-12-31',target_history_sha256='x')
    assert training_signature(metadata, config) != training_signature(metadata, {'meta': {}})
