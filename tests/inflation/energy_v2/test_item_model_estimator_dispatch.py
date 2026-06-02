# tests/energy_v2/test_item_model_estimator_dispatch.py
import numpy as np
import pandas as pd
from inflation.models.item_model import ItemModel, ItemConfig

def _toy_macro(n=60):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2018-01-01", periods=n, freq="MS")
    x1 = rng.normal(size=n).cumsum()
    x2 = rng.normal(size=n).cumsum()
    y = 0.4 * x1 - 0.2 * x2 + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"x1_yoy": x1, "x2_yoy": x2, "target_yoy": y}, index=idx)

def test_estimator_dispatch_ridge():
    macro = _toy_macro()
    cfg = ItemConfig(
        key="toy", label="Toy", weight=0.1, group="g",
        target_col="target_yoy", fred_id="X",
        model_type="multivariate",
        predictors=[
            {"name": "x1_yoy", "lag": 0, "source": "fred"},
            {"name": "x2_yoy", "lag": 0, "source": "fred"},
        ],
        fallback="ar1",
        estimator="ridge",
        alpha_grid=[0.01, 0.1, 1.0],
    )
    m = ItemModel(cfg)
    assert m.fit(macro, train_end="2022-12-01") is True
    assert hasattr(m, "_ridge_alpha")
    val = m.predict_value({"x1_yoy_lag0": 0.5, "x2_yoy_lag0": -0.3})
    assert isinstance(val, float) and not np.isnan(val)

def test_estimator_dispatch_default_ols_unchanged():
    macro = _toy_macro()
    cfg = ItemConfig(
        key="toy", label="Toy", weight=0.1, group="g",
        target_col="target_yoy", fred_id="X",
        model_type="multivariate",
        predictors=[{"name": "x1_yoy", "lag": 0, "source": "fred"}],
        fallback="ar1",
    )
    m = ItemModel(cfg)
    assert m.fit(macro, train_end="2022-12-01") is True
    assert hasattr(m.model, "rsquared")
