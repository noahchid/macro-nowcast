"""Tests for daily FRED data fetcher."""
import numpy as np
import pandas as pd
from labor.data.daily_fetcher import load_daily_config, load_daily_hf, update_daily_hf, compute_daily_transforms


class TestDailyTransforms:
    def test_preserves_level_columns(self):
        dates = pd.date_range("2020-01-01", periods=300, freq="B")
        rng = np.random.default_rng(42)
        df = pd.DataFrame({"vix": 20 + rng.normal(0, 3, 300)}, index=dates)
        config = {"daily_fred": {"vix": {"id": "VIXCLS", "freq": "daily", "transform": "level"}}}
        result = compute_daily_transforms(df, config)
        assert "vix" in result.columns


class TestUpdateDailyHf:
    def test_upsert_deduplicates(self, tmp_path):
        dates = pd.date_range("2020-01-01", periods=5, freq="B")
        old = pd.DataFrame({"vix": [20, 21, 22, 23, 24]}, index=dates)
        path = tmp_path / "daily.parquet"
        old.to_parquet(path)
        new_dates = pd.date_range("2020-01-06", periods=3, freq="B")
        new = pd.DataFrame({"vix": [25, 26, 27]}, index=new_dates)
        result = update_daily_hf(new, path=path)
        assert not result.index.duplicated().any()
