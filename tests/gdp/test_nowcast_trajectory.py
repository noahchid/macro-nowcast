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


def test_bridge_panel_excludes_unreleased_targets():
    import numpy as np
    from gdp.backtest.nowcast_trajectory import _bridge_panel
    monthly = pd.DataFrame({'x': [1., 2., 3.]}, index=pd.to_datetime(['2024-10-01', '2025-01-01', '2025-04-01']))
    quarterly = pd.DataFrame({'goods_growth': [4., 999., 888.], 'gdp_growth': [2., 999., 888.]}, index=monthly.index)
    result = _bridge_panel(monthly, quarterly, pd.Timestamp('2025-01-01'))
    assert result.loc['2024-10-01', 'goods_growth'] == 4.
    assert result.loc['2025-01-01':, ['goods_growth', 'gdp_growth']].isna().all().all()
    assert quarterly.loc['2025-01-01', 'goods_growth'] == 999.


def test_replay_weights_use_emitted_forecasts_and_keep_failed_rows(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    import gdp.backtest.nowcast_trajectory as module
    quarters = pd.date_range('2020-01-01', periods=12, freq='QS')
    monthly = pd.DataFrame({'x': 1.}, index=pd.date_range('2020-01-01', '2023-03-01', freq='MS'))
    quarterly = pd.DataFrame({'x': 1., 'gdp_growth': 100., 'goods_growth': 999.}, index=quarters)
    targets = quarters[-2:]
    advance = pd.Series([2., 3.], index=targets)
    releases = pd.Series(quarters + pd.offsets.QuarterEnd() + pd.Timedelta(days=28), index=quarters)
    calls, mses = [], []
    class Model:
        def __init__(self, *args, **kwargs): pass
        def fit(self, *args, **kwargs): return True
    class Engine:
        def __init__(self, *args, **kwargs): pass
        def compute_nowcast(self, panel, monthly, daily, ref, **kwargs):
            Q = kwargs['target_quarter']
            assert panel.loc[Q:, 'goods_growth'].isna().all()
            assert monthly.index.max().to_period('Q') == Q.to_period('Q')
            calls.append((Q, ref))
            return SimpleNamespace(ensemble_headline=np.nan, bridge_headline=999. if ref == releases.loc[Q] else 7., factor_headline=5., kalman_headline=4., ci_lower=np.nan, ci_upper=np.nan, component_forecasts={'goods': 7.})
    for cls in ('BridgeModel', 'FactorModel', 'KalmanDFM'):
        monkeypatch.setattr(module, cls, Model)
    monkeypatch.setattr(module, 'DailyNowcastEngine', Engine)
    monkeypatch.setattr(module.EnsembleCombiner, 'set_weights_skill', lambda self, values, **kw: mses.append(values.copy()))
    result = module.run_trajectory(quarterly, monthly, pd.DataFrame(), {}, {}, advance, releases, oos_start=str(targets[0].date()), use_hf=False)
    assert len(result) == len(calls) > 0
    assert result.nowcast.isna().all()  # missing output must remain visible
    assert result.bridge.notna().all()
    import json
    assert result.fit_status.map(json.loads).map(lambda row: row['factor_fitted'] and row['kalman_fitted']).all()
    assert result.forecast_degradations.map(json.loads).map(lambda row: row == []).all()
    assert mses and all(m == {'bridge': 25., 'factor': 9., 'kalman': 4.} for m in mses)
    assert any(ref.to_period('Q') > Q.to_period('Q') for Q, ref in calls)


def test_replay_rejects_zero_step():
    import pytest
    from gdp.backtest.nowcast_trajectory import run_trajectory
    with pytest.raises(ValueError, match='positive'):
        run_trajectory(None, None, None, {}, {}, None, None, ref_step_days=0)


def test_delayed_release_is_unavailable_to_panel_and_weights():
    from gdp.backtest.nowcast_trajectory import _bridge_panel, _released_mses
    periods = pd.to_datetime(['2024-07-01', '2024-10-01', '2025-01-01'])
    monthly = pd.DataFrame({'x': [1., 2., 3.]}, index=periods)
    quarterly = pd.DataFrame({'goods_growth': [2., 999., 888.]}, index=periods)
    releases = pd.Series(pd.to_datetime(['2024-10-30', '2025-03-20', '2025-04-30']), index=periods)
    ref = pd.Timestamp('2025-03-20')
    result = _bridge_panel(monthly, quarterly, periods[-1], ref, releases)
    assert result.loc['2024-07-01', 'goods_growth'] == 2.
    assert result.loc['2024-10-01':, 'goods_growth'].isna().all()
    history = [(pd.Timestamp('2024-10-30'), {'bridge': 4.}), (ref, {'bridge': 999.})]
    assert _released_mses(history, ref, 12) == {'bridge': 4.}
    assert _released_mses(history, ref + pd.Timedelta(days=1), 1) == {'bridge': 999.}


def test_replay_refits_when_delayed_prior_quarter_is_released(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    import gdp.backtest.nowcast_trajectory as module
    quarters = pd.date_range('2020-01-01', periods=16, freq='QS')
    Q = quarters[-1]
    previous = quarters[-2]
    delayed = Q + pd.Timedelta(days=80)
    monthly = pd.DataFrame({'x': 1.}, index=pd.date_range(quarters[0], Q + pd.Timedelta(days=120), freq='MS'))
    quarterly = pd.DataFrame({'gdp_growth': 2., 'goods_growth': 999.}, index=quarters)
    advance = pd.Series([2.], index=[Q])
    releases = pd.Series(quarters + pd.offsets.QuarterEnd() + pd.Timedelta(days=28), index=quarters)
    releases.loc[previous] = delayed
    fit_ends, checks = [], []
    class Model:
        def __init__(self, *args, **kwargs): pass
        def fit(self, panel, *args, **kwargs):
            if 'train_end' in kwargs:
                fit_ends.append(pd.Timestamp(kwargs['train_end']))
            return True
    class Engine:
        def __init__(self, *args, **kwargs): pass
        def compute_nowcast(self, panel, monthly, daily, ref, **kwargs):
            assert pd.notna(panel.loc[previous, 'goods_growth']) == (ref > delayed)
            checks.append(ref)
            return SimpleNamespace(ensemble_headline=2., bridge_headline=2., factor_headline=2., kalman_headline=2., ci_lower=1., ci_upper=3., component_forecasts={'goods': 2.})
    for cls in ('BridgeModel', 'FactorModel', 'KalmanDFM'):
        monkeypatch.setattr(module, cls, Model)
    monkeypatch.setattr(module, 'DailyNowcastEngine', Engine)
    monkeypatch.setattr(module, 'GDPAggregator', lambda *args: object())
    source_config = {'additional_fred_series': {'custom_fiscal': {
        'id': 'FISCAL', 'freq': 'quarterly', 'release_lag_days': 70}}}
    original_mask = module._mask_monthly
    seen_contracts = []
    def checked_mask(*args, **kwargs):
        seen_contracts.append(kwargs.get('source_config'))
        return original_mask(*args, **kwargs)
    monkeypatch.setattr(module, '_mask_monthly', checked_mask)
    result = module.run_trajectory(quarterly, monthly, pd.DataFrame(), {'goods': object()}, {}, advance, releases, oos_start=str(Q.date()), use_hf=False, source_config=source_config)
    assert seen_contracts and all(c == source_config for c in seen_contracts)
    early = result[result.ref_date <= delayed]
    late = result[result.ref_date > delayed]
    assert len(early) and len(late)
    assert (early.training_last_released_quarter < previous).all()
    assert (late.training_last_released_quarter == previous).all()
    assert previous in fit_ends and quarters[-3] in fit_ends
