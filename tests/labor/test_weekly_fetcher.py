"""Tests for weekly FRED data fetcher."""
import numpy as np
import pandas as pd
import pytest
from labor.data.weekly_fetcher import load_weekly_config, load_weekly_hf, update_weekly_hf, compute_weekly_transforms


class TestWeeklyTransforms:
    def test_adds_4wk_ma(self):
        dates = pd.date_range("2020-01-02", periods=10, freq="W-THU")
        df = pd.DataFrame({"icsa": np.random.default_rng(42).normal(220, 20, 10)}, index=dates)
        config = {"weekly_fred": {"icsa": {"id": "ICSA", "freq": "weekly", "transform": "level"}}}
        result = compute_weekly_transforms(df, config)
        assert "icsa_4wma" in result.columns

    def test_adds_wow(self):
        dates = pd.date_range("2020-01-02", periods=10, freq="W-THU")
        df = pd.DataFrame({"icsa": range(200, 210)}, index=dates)
        config = {"weekly_fred": {"icsa": {"id": "ICSA", "freq": "weekly", "transform": "level"}}}
        result = compute_weekly_transforms(df, config)
        assert "icsa_wow" in result.columns

    def test_adds_yoy_52wk(self):
        dates = pd.date_range("2020-01-02", periods=60, freq="W-THU")
        df = pd.DataFrame({"icsa": range(200, 260)}, index=dates)
        config = {"weekly_fred": {"icsa": {"id": "ICSA", "freq": "weekly", "transform": "level"}}}
        result = compute_weekly_transforms(df, config)
        assert "icsa_yoy" in result.columns


class TestUpdateWeeklyHf:
    def test_upsert_deduplicates(self, tmp_path):
        dates = pd.date_range("2020-01-02", periods=4, freq="W-THU")
        old = pd.DataFrame({"icsa": [200, 210, 205, 215]}, index=dates)
        path = tmp_path / "weekly.parquet"
        old.to_parquet(path)
        new_dates = pd.date_range("2020-01-23", periods=3, freq="W-THU")
        new = pd.DataFrame({"icsa": [216, 220, 225]}, index=new_dates)
        result = update_weekly_hf(new, path=path)
        assert not result.index.duplicated().any()
        assert len(result) == 6
