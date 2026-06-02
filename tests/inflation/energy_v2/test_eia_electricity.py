import pandas as pd
from inflation.data.eia_electricity import build_yoy_from_levels


def test_yoy_from_levels_basic():
    idx = pd.date_range("2024-01-01", periods=24, freq="MS")
    levels = pd.Series(range(100, 124), index=idx, name="electricity_price")
    yoy = build_yoy_from_levels(levels)
    # YoY for 2025-01 = (112/100 - 1)*100 = 12.0
    assert abs(yoy.loc["2025-01-01"] - 12.0) < 1e-6
    assert yoy.loc[:"2024-12-01"].isna().all()
