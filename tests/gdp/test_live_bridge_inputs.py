"""Live bridge inputs must not depend on publication of the target GDP outcome."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from gdp.data.transforms import merge_bridge_inputs
from gdp.nowcast.daily_engine import DailyNowcastEngine


def test_current_month_releases_reach_live_bridge_without_changing_factor_inputs():
    monthly = pd.DataFrame({
        "retail_sales_mom": [1., 2., 3., 8.],
        "trade_balance": [-50_000., -51_000., -52_000., -40_000.],
    }, index=pd.date_range("2026-01-01", periods=4, freq="MS"))
    original = monthly.copy(deep=True)
    quarterly = pd.DataFrame({"pce_goods_growth": [2.0]}, index=pd.to_datetime(["2026-01-01"]))
    current = pd.Timestamp("2026-04-01")
    # The old inner join dropped the exact monthly release this nowcast needs.
    assert current not in monthly.resample("QS").mean().join(quarterly, how="inner").index
    merged = merge_bridge_inputs(monthly, quarterly)
    assert merged.loc[current, "retail_sales_mom"] == 8.0
    assert np.isnan(merged.loc[current, "pce_goods_growth"])
    assert merged.loc[current, "trade_balance_change"] == 11.0

    bridge = Mock()
    bridge.forecast_one.side_effect = lambda panel, when: float(panel.loc[current, "retail_sales_mom"])
    bridge.bootstrap_samples.side_effect = lambda point, n_boot, rng: np.full(n_boot, point)
    factor = Mock(_indicator_cols=list(monthly.columns))
    factor.predict.return_value = 4.0
    factor.bootstrap_samples.side_effect = lambda point, n_boot, rng: np.full(n_boot, point)
    aggregator = SimpleNamespace(headline=lambda values: values["pce_goods"],
                                 aggregate_samples=lambda values: values["pce_goods"])
    ensemble = SimpleNamespace(combine=lambda bridge, factor: (bridge + factor) / 2,
                               combine_samples=lambda bridge, factor: (bridge + factor) / 2)
    engine = DailyNowcastEngine({"pce_goods": bridge}, factor, ensemble, aggregator, {})
    result = engine.compute_nowcast(merged, monthly, pd.DataFrame(), pd.Timestamp("2026-05-15"), n_boot=20)
    assert result.bridge_headline == 8.0
    assert result.ensemble_headline == 6.0
    pd.testing.assert_frame_equal(factor.predict.call_args.args[0], original.resample("QS").mean().iloc[-1:])
    pd.testing.assert_frame_equal(monthly, original)
    assert "trade_balance_change" not in factor.predict.call_args.args[0]
