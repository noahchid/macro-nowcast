import numpy as np
import pytest
from gdp.backtest.walk_forward import _compute_threshold_probs


class Draws:
    def __init__(self, value): self.value=value; self.calls=[]
    def bootstrap_samples(self, point, n_boot, rng):
        self.calls.append(point)
        return np.full(n_boot,self.value)
    def get_samples(self,n_samples,rng):return np.full(n_samples,self.value)


class Aggregator:
    def __init__(self, point=0.): self.point=point;self.components=None
    def headline(self, forecasts): return self.point
    def aggregate_samples(self, components):
        self.components=components
        return next(iter(components.values())) if components else np.full(100,np.nan)


def compute(agg, bridge, factor, factor_point, kalman=None, kalman_point=np.nan, components=None):
    return _compute_threshold_probs({'goods':bridge},agg,components or {'goods':0.},factor,factor_point,
        .2,.5,100,np.random.default_rng(1),kalman_model=kalman,kalman_fc=kalman_point,w_kalman=.3)


def test_missing_factor_does_not_transfer_its_weight_to_bridge():
    factor=Draws(999.)
    probs,bounds=compute(Aggregator(),Draws(0.),factor,np.nan,Draws(10.),10.)
    assert probs['prob_gt_3.0']==pytest.approx(.6)  # .3 / (.2 + .3), not .3
    assert bounds['ci_lower_5']==0. and bounds['ci_upper_95']==10.
    assert factor.calls==[]


def test_nonfinite_bridge_point_excludes_stale_finite_draws():
    probs,bounds=compute(Aggregator(point=np.nan),Draws(999.),Draws(-2.),-2.)
    assert probs['prob_gt_0.0']==0.
    assert probs['prob_lt_0.0']==1.
    assert bounds['ci_upper_95']==-2.


def test_missing_positive_weight_uncertainty_returns_missing_probabilities():
    probs,bounds=compute(Aggregator(),Draws(0.),Draws(np.nan),2.)
    assert set(probs)=={'prob_gt_0.0','prob_gt_1.0','prob_gt_2.0','prob_gt_3.0','prob_lt_0.0'}
    assert all(np.isnan(v) for v in probs.values())
    assert all(np.isnan(v) for v in bounds.values())


def test_missing_component_point_never_becomes_zero_forecast_draws():
    bridge=Draws(99.);agg=Aggregator(point=np.nan)
    probs,bounds=compute(agg,bridge,Draws(-2.),-2.,components={'goods':np.nan})
    assert bridge.calls==[]
    assert agg.components=={}
    assert bounds['ci_upper_95']==-2.


def test_no_available_point_preserves_missing_probabilities():
    probs,bounds=compute(Aggregator(point=np.nan),Draws(99.),Draws(99.),np.nan)
    assert all(np.isnan(v) for v in probs.values())
    assert all(np.isnan(v) for v in bounds.values())


def test_two_model_regime_does_not_enable_zero_weight_kalman_only_for_samples():
    probs, bounds = _compute_threshold_probs(
        {}, Aggregator(point=np.nan), {}, Draws(99.), np.nan,
        .5, .5, 100, np.random.default_rng(1),
        kalman_model=Draws(3.), kalman_fc=3., w_kalman=0., include_kalman=False)
    assert all(np.isnan(value) for value in probs.values())
    assert all(np.isnan(value) for value in bounds.values())


def test_aggregator_cannot_drop_uncertainty_for_a_finite_bridge_component():
    class DroppingAggregator(Aggregator):
        def aggregate_samples(self, components): return np.ones(100)
    probs, bounds = compute(DroppingAggregator(point=2.), Draws(np.nan), Draws(1.), 1.)
    assert all(np.isnan(value) for value in probs.values())
    assert all(np.isnan(value) for value in bounds.values())


def test_kalman_samples_receive_same_inference_panel_and_target():
    import pandas as pd
    panel = pd.DataFrame({'x': [1.]}, index=pd.to_datetime(['2026-01-01']))
    target = pd.Timestamp('2026-01-01')
    class TargetDraws:
        def get_samples(self, n_samples, rng, monthly_panel, target_quarter):
            assert monthly_panel is panel
            assert target_quarter == target
            return np.full(n_samples, 3.)
    _, bounds = _compute_threshold_probs(
        {}, Aggregator(point=np.nan), {}, Draws(99.), np.nan,
        0., 0., 100, np.random.default_rng(1),
        kalman_model=TargetDraws(), kalman_fc=3., w_kalman=1.,
        kalman_monthly_panel=panel, target_quarter=target)
    assert bounds['ci_lower_5'] == bounds['ci_upper_95'] == 3.
