"""Tests for GDP data transforms."""

import numpy as np
import pandas as pd
import pytest

from gdp.data.transforms import (
    compute_qoq_saar,
    compute_yoy,
    compute_mom,
    bridge_monthly_to_quarterly,
)


class TestQoQSAAR:
    def test_constant_level_gives_zero_growth(self):
        dates = pd.date_range("2020-01-01", periods=8, freq="QS")
        levels = pd.Series([100.0] * 8, index=dates)
        result = compute_qoq_saar(levels)
        assert np.allclose(result.dropna().values, 0.0, atol=1e-10)

    def test_known_growth_rate(self):
        dates = pd.date_range("2020-01-01", periods=4, freq="QS")
        levels = pd.Series([100.0, 101.0, 102.01, 103.0301], index=dates)
        result = compute_qoq_saar(levels)
        expected_saar = ((1.01) ** 4 - 1) * 100
        assert abs(result.iloc[-1] - expected_saar) < 0.01

    def test_negative_growth(self):
        dates = pd.date_range("2020-01-01", periods=3, freq="QS")
        levels = pd.Series([100.0, 95.0, 90.25], index=dates)
        result = compute_qoq_saar(levels)
        assert result.iloc[-1] < -15.0


class TestBridgeMonthlyToQuarterly:
    def test_full_quarter_averages_three_months(self):
        dates = pd.date_range("2020-01-01", periods=6, freq="MS")
        monthly = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=dates)
        result = bridge_monthly_to_quarterly(monthly)
        assert result.loc["2020-01-01"] == pytest.approx(2.0)
        assert result.loc["2020-04-01"] == pytest.approx(5.0)

    def test_partial_quarter_uses_available_months(self):
        dates = pd.date_range("2020-01-01", periods=4, freq="MS")
        monthly = pd.Series([1.0, 2.0, 3.0, 4.0], index=dates)
        result = bridge_monthly_to_quarterly(monthly, partial=True)
        assert result.loc["2020-04-01"] == pytest.approx(4.0)

    def test_partial_false_drops_incomplete_quarter(self):
        dates = pd.date_range("2020-01-01", periods=4, freq="MS")
        monthly = pd.Series([1.0, 2.0, 3.0, 4.0], index=dates)
        result = bridge_monthly_to_quarterly(monthly, partial=False)
        assert "2020-04-01" not in result.index


class TestYoYMoM:
    def test_yoy_12_month_change(self):
        dates = pd.date_range("2019-01-01", periods=24, freq="MS")
        levels = pd.Series(range(100, 124), index=dates, dtype=float)
        result = compute_yoy(levels)
        assert result.iloc[12] == pytest.approx(12.0, rel=0.01)

    def test_mom_1_month_change(self):
        dates = pd.date_range("2020-01-01", periods=3, freq="MS")
        levels = pd.Series([100.0, 105.0, 110.0], index=dates)
        result = compute_mom(levels)
        assert result.iloc[1] == pytest.approx(5.0, rel=0.01)
