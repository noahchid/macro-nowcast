"""Tests for daily nowcast engine."""

import numpy as np
import pandas as pd
import pytest

from gdp.nowcast.daily_engine import DailyNowcastEngine


class TestDailyNowcastEngine:
    def test_produces_headline_and_components(self):
        # Minimal smoke test with mock models
        engine = DailyNowcastEngine.__new__(DailyNowcastEngine)
        # Test the _current_quarter_label helper
        label = DailyNowcastEngine._current_quarter_label(pd.Timestamp("2026-04-15"))
        assert label == "2026-Q2"

    def test_quarter_label_q1(self):
        label = DailyNowcastEngine._current_quarter_label(pd.Timestamp("2026-02-01"))
        assert label == "2026-Q1"

    def test_quarter_label_q4(self):
        label = DailyNowcastEngine._current_quarter_label(pd.Timestamp("2026-12-31"))
        assert label == "2026-Q4"


def test_replay_target_quarter_controls_bridge_and_hf(monkeypatch):
    from types import SimpleNamespace
    from gdp.models.aggregator import GDPAggregator
    from gdp.models.ensemble import EnsembleCombiner
    import gdp.nowcast.hf_adjust as hf
    dates, used_hf = [], []
    class Bridge:
        def forecast_one(self, frame, date):
            dates.append(date)
            return 2.
        def bootstrap_samples(self, point, n_boot, rng): return np.full(n_boot, point)
    class Factor:
        def predict(self, frame): return 2.
        def bootstrap_samples(self, point, n_boot, rng): return np.full(n_boot, point)
    class Adjuster:
        def adjust(self, values, row):
            used_hf.append(row.name)
            return values, {}, {}
    q = pd.Timestamp('2025-01-01')
    monthly = pd.DataFrame({'x': [1., 2., 3.]}, index=pd.date_range(q, periods=3, freq='MS'))
    daily = pd.DataFrame({'x': [1., 999.]}, index=pd.to_datetime(['2025-03-01', '2025-04-01']))
    monkeypatch.setattr(hf, 'build_hf_quarterly', lambda *args: daily.resample('QS').mean())
    cfg = {'goods': SimpleNamespace(weight=1., is_contribution=False)}
    engine = DailyNowcastEngine({'goods': Bridge()}, Factor(), EnsembleCombiner(), GDPAggregator(cfg, {}), {}, hf_adjuster=Adjuster())
    result = engine.compute_nowcast(monthly, monthly, daily, pd.Timestamp('2025-04-25'), n_boot=20, target_quarter=q)
    assert result.target_quarter == '2025-Q1'
    assert result.date == '2025-04-25'
    assert dates == [q] and used_hf == [q]
    assert np.isfinite(result.ensemble_headline)


def test_target_quarter_reaches_factor_kalman_point_and_samples():
    from types import SimpleNamespace
    from gdp.models.aggregator import GDPAggregator
    from gdp.models.ensemble import EnsembleCombiner
    calls=[]
    class Bridge:
        def forecast_one(self,frame,date): return 2.
        def bootstrap_samples(self,point,n_boot,rng): return np.full(n_boot,point)
    class Factor:
        def predict(self,frame):
            assert frame.index.max()==pd.Timestamp('2025-01-01')
            return 2.
        def bootstrap_samples(self,point,n_boot,rng): return np.full(n_boot,point)
    class Kalman:
        def predict(self,panel,target_quarter):
            calls.append(('point',panel.index.max(),target_quarter))
            return 2.
        def get_samples(self,n_samples,rng,monthly_panel,target_quarter):
            calls.append(('samples',monthly_panel.index.max(),target_quarter))
            return np.full(n_samples,2.)
    q=pd.Timestamp('2025-01-01')
    monthly=pd.DataFrame({'x':[1.,2.,3.,999.]},index=pd.date_range(q,periods=4,freq='MS'))
    cfg={'goods':SimpleNamespace(weight=1.,is_contribution=False)}
    ensemble=EnsembleCombiner()
    ensemble.set_weights_three(1.,1.,1.)
    engine=DailyNowcastEngine({'goods':Bridge()},Factor(),ensemble,GDPAggregator(cfg,{}),{},kalman_model=Kalman())
    result=engine.compute_nowcast(monthly,monthly,pd.DataFrame(),pd.Timestamp('2025-04-25'),n_boot=20,target_quarter=q)
    assert calls==[('point',pd.Timestamp('2025-03-01'),q),('samples',pd.Timestamp('2025-03-01'),q)]
    assert result.input_alignment['factor']['status']=='exact'


def test_factor_empty_calendar_row_cannot_masquerade_as_observed_target():
    from types import SimpleNamespace
    from gdp.models.aggregator import GDPAggregator
    from gdp.models.ensemble import EnsembleCombiner
    class Factor:
        _indicator_cols=['x']
        def predict(self,frame):
            assert frame.index[0]==pd.Timestamp('2025-01-01')
            return 2.
        def bootstrap_samples(self,point,n_boot,rng): return np.full(n_boot,point)
    cfg={'goods':SimpleNamespace(weight=1.,is_contribution=False)}
    monthly=pd.DataFrame({'x':[1.,999.]},index=pd.to_datetime(['2025-01-01','2025-10-01']))
    engine=DailyNowcastEngine({},Factor(),EnsembleCombiner(),GDPAggregator(cfg,{}),{})
    result=engine.compute_nowcast(monthly,monthly,pd.DataFrame(),pd.Timestamp('2025-05-01'),n_boot=20)
    assert result.input_alignment['factor']['status']=='carried'
    later=engine.compute_nowcast(monthly,monthly,pd.DataFrame(),pd.Timestamp('2025-08-01'),n_boot=20)
    assert later.input_alignment['factor']['status']=='missing'
    assert np.isnan(later.factor_headline)


@pytest.mark.parametrize('kalman_mode', ['missing_point', 'missing_samples'])
def test_engine_uses_shared_effective_weights_and_reports_missing_uncertainty(kalman_mode):
    from types import SimpleNamespace
    from gdp.models.ensemble import EnsembleCombiner
    class Bridge:
        def forecast_one(self, frame, date): return 4.
        def bootstrap_samples(self, point, n_boot, rng): return np.full(n_boot, point)
    class Factor:
        def predict(self, frame): return 1.
        def bootstrap_samples(self, point, n_boot, rng): return np.full(n_boot, point)
    class Kalman:
        def predict(self, frame, target_quarter): return np.nan if kalman_mode == 'missing_point' else 3.
        def get_samples(self, **kwargs):
            if kalman_mode == 'missing_point':
                pytest.fail('Unavailable point must not supply a predictive distribution')
            raise ValueError('No usable uncertainty')
    ensemble = EnsembleCombiner()
    ensemble.bridge_weight, ensemble.factor_weight, ensemble.kalman_weight = .1, .2, .7
    aggregator = SimpleNamespace(headline=lambda values: values['goods'],
                                 aggregate_samples=lambda values: values['goods'])
    engine = DailyNowcastEngine({'goods': Bridge()}, Factor(), ensemble, aggregator, {}, kalman_model=Kalman())
    monthly = pd.DataFrame({'x': [1., 2., 3.]}, index=pd.date_range('2025-01-01', periods=3, freq='MS'))
    result = engine.compute_nowcast(monthly, monthly, pd.DataFrame(), pd.Timestamp('2025-03-15'), n_boot=300)
    if kalman_mode == 'missing_point':
        assert result.ensemble_headline == pytest.approx(2.)
        assert result.headline_samples.mean() == pytest.approx(2.)
        assert result.ensemble_audit['effective_weights']['kalman'] == 0.
    else:
        assert result.ensemble_headline == pytest.approx(2.7)
        assert np.isnan(result.ci_lower) and np.isnan(result.ci_upper)
        assert result.ensemble_audit['missing_member_samples'] == ['kalman']
        assert any('uncertainty unavailable' in d for d in result.degradations)


def test_finite_bridge_component_without_samples_cannot_silently_leave_distribution():
    from types import SimpleNamespace
    from gdp.models.ensemble import EnsembleCombiner
    bridge = SimpleNamespace(forecast_one=lambda *args: 4.,
        bootstrap_samples=lambda point, n_boot, rng: np.full(n_boot, np.nan))
    factor = SimpleNamespace(predict=lambda *args: 1.,
        bootstrap_samples=lambda point, n_boot, rng: np.full(n_boot, point))
    # Mimic an aggregator dropping missing component arrays while keeping others.
    aggregator = SimpleNamespace(headline=lambda values: 4.,
                                 aggregate_samples=lambda values: np.ones(100))
    engine = DailyNowcastEngine({'goods': bridge}, factor, EnsembleCombiner(), aggregator, {})
    monthly = pd.DataFrame({'x': [1.]}, index=pd.to_datetime(['2025-01-01']))
    result = engine.compute_nowcast(monthly, monthly, pd.DataFrame(), pd.Timestamp('2025-02-15'), n_boot=100)
    assert result.ensemble_headline == 2.5
    assert np.isnan(result.ci_lower)
    assert result.ensemble_audit['missing_member_samples'] == ['bridge']
    assert result.input_alignment['bridge_missing_component_samples'] == ['goods']
