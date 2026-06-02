"""Tests for data transform functions."""

import numpy as np
import pandas as pd
import pytest

from labor.data.transforms import (
    compute_yoy, compute_mom, compute_wow,
    compute_4wk_ma, compute_monthly_avg,
    compute_all_transforms,
)


class TestYoY:
    def test_basic_yoy(self):
        dates = pd.date_range("2020-01-01", periods=24, freq="MS")
        vals = pd.Series(range(100, 124), index=dates)
        yoy = compute_yoy(vals)
        # month 12: (112/100 - 1)*100 = 12%
        assert yoy.iloc[12] == pytest.approx((112 / 100 - 1) * 100)

    def test_first_12_are_nan(self):
        dates = pd.date_range("2020-01-01", periods=24, freq="MS")
        vals = pd.Series(range(100, 124), index=dates)
        yoy = compute_yoy(vals)
        assert yoy.iloc[:12].isna().all()


class TestMoM:
    def test_basic_mom(self):
        dates = pd.date_range("2020-01-01", periods=3, freq="MS")
        vals = pd.Series([100, 102, 105], index=dates)
        mom = compute_mom(vals)
        assert mom.iloc[1] == pytest.approx(2.0)
        assert mom.iloc[2] == pytest.approx((105 / 102 - 1) * 100)


class TestWoW:
    def test_basic_wow(self):
        dates = pd.date_range("2020-01-02", periods=4, freq="W-THU")
        vals = pd.Series([200, 210, 205, 215], index=dates)
        wow = compute_wow(vals)
        assert wow.iloc[1] == pytest.approx((210 / 200 - 1) * 100)


class TestMovingAverage:
    def test_4wk_ma(self):
        dates = pd.date_range("2020-01-02", periods=6, freq="W-THU")
        vals = pd.Series([200, 210, 205, 215, 220, 225], index=dates)
        ma = compute_4wk_ma(vals)
        expected = (205 + 215 + 220 + 225) / 4
        assert ma.iloc[5] == pytest.approx(expected)

    def test_first_3_are_nan(self):
        dates = pd.date_range("2020-01-02", periods=6, freq="W-THU")
        vals = pd.Series([200, 210, 205, 215, 220, 225], index=dates)
        ma = compute_4wk_ma(vals)
        assert ma.iloc[:3].isna().all()


class TestMonthlyAvg:
    def test_averages_within_month(self):
        dates = pd.date_range("2020-01-02", periods=8, freq="W-THU")
        vals = pd.Series([200, 210, 205, 215, 220, 225, 230, 235], index=dates)
        monthly = compute_monthly_avg(vals)
        assert len(monthly) >= 1
        assert not monthly.isna().all()

    def test_partial_month(self):
        dates = pd.to_datetime(["2020-03-05", "2020-03-12"])
        vals = pd.Series([200, 210], index=dates)
        monthly = compute_monthly_avg(vals)
        assert monthly.iloc[0] == pytest.approx(205.0)
