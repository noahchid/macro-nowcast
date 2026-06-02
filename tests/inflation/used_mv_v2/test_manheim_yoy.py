# tests/used_mv_v2/test_manheim_yoy.py
import pandas as pd
from inflation.data.external_loaders import manheim_yoy_from_index

def test_manheim_yoy_from_index_level():
    idx = pd.date_range("2023-01-01", periods=24, freq="MS")
    level = pd.Series(range(100, 124), index=idx)  # +1/mo
    yoy = manheim_yoy_from_index(level)
    # 2024-01: (112/100 - 1)*100 = 12.0
    assert abs(yoy.loc["2024-01-01"] - 12.0) < 1e-9
    assert yoy.loc[:"2023-12-01"].isna().all()
