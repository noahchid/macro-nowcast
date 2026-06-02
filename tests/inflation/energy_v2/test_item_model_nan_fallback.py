import numpy as np
import pandas as pd
from inflation.models.item_model import ItemModel, ItemConfig

def _fit_ridge_toy():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2018-01-01", periods=80, freq="MS")
    g = rng.normal(size=80).cumsum()
    e = rng.normal(size=80).cumsum()
    y = 0.6 * g + 0.2 * e + rng.normal(scale=0.1, size=80)
    macro = pd.DataFrame({
        "gasoline_retail_yoy": g, "electricity_price_yoy": e, "y_yoy": y,
    }, index=idx)
    cfg = ItemConfig(
        key="t", label="t", weight=0.1, group="g", target_col="y_yoy", fred_id="X",
        model_type="multivariate",
        predictors=[
            {"name": "gasoline_retail_yoy", "lag": 0, "source": "daily"},
            {"name": "electricity_price_yoy", "lag": 2, "source": "fred"},
        ],
        fallback="ar1", estimator="ridge", alpha_grid=[0.1, 1.0],
    )
    m = ItemModel(cfg)
    m.fit(macro, train_end="2022-12-01")
    return m

def test_nan_returns_nan_when_no_fallback():
    m = _fit_ridge_toy()
    out = m.predict_value({"gasoline_retail_yoy_lag0": np.nan,
                          "electricity_price_yoy_lag2": 1.0})
    assert np.isnan(out)

def test_monthly_fallback_substitutes_nan_features():
    m = _fit_ridge_toy()
    out = m.predict_value(
        {"gasoline_retail_yoy_lag0": np.nan,
         "electricity_price_yoy_lag2": 1.0},
        monthly_fallback={"gasoline_retail_yoy": 5.0},
    )
    assert isinstance(out, float) and not np.isnan(out)
