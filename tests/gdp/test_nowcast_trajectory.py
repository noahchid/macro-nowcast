"""Tests for the intra-quarter trajectory harness masking (no network/models)."""
import pandas as pd

from gdp.backtest.nowcast_trajectory import _mask_monthly, _mask_daily, _quarter_label


def test_quarter_label():
    assert _quarter_label(pd.Timestamp("2025-10-01")) == "2025-Q4"
    assert _quarter_label(pd.Timestamp("2025-01-15")) == "2025-Q1"


def test_mask_monthly_publication_lag():
    idx = pd.to_datetime(["2025-01-01", "2025-02-01", "2025-03-01"])
    df = pd.DataFrame({"x": [1, 2, 3]}, index=idx)
    # Jan month-end = 2025-01-31; +30d = 2025-03-02. As of 2025-03-01, Jan NOT yet published.
    m = _mask_monthly(df, pd.Timestamp("2025-03-01"), lag_days=30)
    assert len(m) == 0
    # As of 2025-03-05, Jan (pub 03-02) is in; Feb (28th +30 = 03-30) not yet.
    m2 = _mask_monthly(df, pd.Timestamp("2025-03-05"), lag_days=30)
    assert list(m2.index) == [pd.Timestamp("2025-01-01")]


def test_mask_monthly_no_future_leak():
    idx = pd.date_range("2024-10-01", "2025-06-01", freq="MS")
    df = pd.DataFrame({"x": range(len(idx))}, index=idx)
    m = _mask_monthly(df, pd.Timestamp("2025-04-15"), lag_days=30)
    # nothing published after the ref date
    assert (m.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=30) <= pd.Timestamp("2025-04-15")).all()
    # latest available should be Feb 2025 (Feb-end 02-28 +30 = 03-30 <= 04-15; Mar-end 03-31+30=04-30 > 04-15)
    assert m.index[-1] == pd.Timestamp("2025-02-01")


def test_mask_daily():
    idx = pd.date_range("2025-03-01", "2025-03-10", freq="D")
    df = pd.DataFrame({"y": range(len(idx))}, index=idx)
    m = _mask_daily(df, pd.Timestamp("2025-03-05"), lag_days=2)
    assert m.index[-1] == pd.Timestamp("2025-03-03")
