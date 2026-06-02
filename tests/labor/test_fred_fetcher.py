"""Tests for monthly FRED data fetcher."""
from labor.data.fred_fetcher import _collect_fred_series, _load_config


class TestCollectFredSeries:
    def test_collects_from_target_predictors(self):
        config = _load_config()
        series = _collect_fred_series(config)
        assert "jolts_layoffs" in series
        assert series["jolts_layoffs"] == "JTSLDL"

    def test_skips_self_source_predictors(self):
        config = _load_config()
        series = _collect_fred_series(config)
        assert "icsa_ar1" not in series
        assert "unemployment_ar1" not in series

    def test_includes_target_series(self):
        config = _load_config()
        series = _collect_fred_series(config)
        assert "UNRATE" in series.values()
        assert "PAYEMS" in series.values()
