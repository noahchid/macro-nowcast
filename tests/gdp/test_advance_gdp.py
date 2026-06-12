"""Tests for the advance-GDP target loader and revision-floor stats (no network)."""
import pandas as pd

from gdp.data.advance_gdp import revision_stats, save_advance_gdp, load_advance_gdp


def _q(vals, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(vals), freq="QS")
    return pd.Series(vals, index=idx)


def test_revision_stats_basic():
    adv = _q([2.0, 3.0, 1.0, 0.0])
    rev = _q([2.5, 3.0, 0.0, 1.0])  # diffs: +0.5, 0, -1.0, +1.0 -> |.| mean 0.625
    s = revision_stats(adv, rev)
    assert s["n"] == 4
    assert abs(s["mean_abs"] - 0.625) < 1e-9
    assert abs(s["max_abs"] - 1.0) < 1e-9


def test_revision_stats_exclude():
    adv = _q([2.0, 3.0, 1.0, 0.0], start="2020-01-01")
    rev = _q([10.0, 3.0, 1.0, 0.0], start="2020-01-01")  # huge diff only in 2020-Q1
    s = revision_stats(adv, rev, exclude=["2020-01-01"])
    assert s["n"] == 3
    assert s["mean_abs"] == 0.0  # the outlier quarter excluded


def test_save_load_roundtrip(tmp_path):
    adv = _q([2.0, 3.0, 1.0])
    p = tmp_path / "adv.csv"
    save_advance_gdp(adv, p)
    back = load_advance_gdp(p)
    assert list(back.round(3)) == [2.0, 3.0, 1.0]
    assert back.index[0] == pd.Timestamp("2024-01-01")
