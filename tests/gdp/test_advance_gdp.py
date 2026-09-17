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


def test_first_finite_value_keeps_its_own_release_date(monkeypatch):
    import numpy as np
    from gdp.data.advance_gdp import fetch_advance_gdp
    rows=pd.DataFrame({'date':pd.to_datetime(['2024-01-01']*3),
                       'realtime_start':pd.to_datetime(['2024-04-01','2024-04-25','2024-05-30']),
                       'value':[np.nan,1.6,1.3]})
    monkeypatch.setattr('gdp.data.vintage_cache.load_releases',lambda *a,**k:rows)
    result=fetch_advance_gdp()
    assert result.iloc[0].gdp_growth_advance==1.6
    assert result.iloc[0].advance_release_date==pd.Timestamp('2024-04-25')


def test_refit_bootstrap_validates_before_replacing_and_offline_never_fetches(tmp_path,monkeypatch):
    import pytest
    from gdp.data.advance_gdp import ensure_advance_gdp
    path=tmp_path/'advance.csv'
    with pytest.raises(RuntimeError,match='missing'):
        ensure_advance_gdp(path=path)
    frame=pd.DataFrame({'gdp_growth_advance':[1.6],'advance_release_date':['2024-04-25']},index=pd.to_datetime(['2024-01-01']))
    monkeypatch.setattr('gdp.data.advance_gdp.fetch_advance_gdp',lambda **k:frame)
    ensure_advance_gdp(path=path,refresh=True,expected_latest='2024-01-01')
    before=path.read_bytes()
    frame.loc[:,'gdp_growth_advance']=float('nan')
    with pytest.raises(ValueError,match='Invalid'):
        ensure_advance_gdp(path=path,refresh=True)
    assert path.read_bytes()==before
    monkeypatch.setattr('gdp.data.advance_gdp.fetch_advance_gdp',lambda **k:(_ for _ in ()).throw(AssertionError('offline fetch')))
    assert len(ensure_advance_gdp(path=path))==1
    with pytest.raises(ValueError,match='latest fitted quarter'):
        ensure_advance_gdp(path=path,expected_latest='2024-04-01')
