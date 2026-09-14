"""Tests for ensemble combiner."""

import numpy as np
import pytest

from gdp.models.ensemble import EnsembleCombiner


class TestEnsembleCombiner:
    def test_equal_mse_gives_equal_weights(self):
        combiner = EnsembleCombiner(min_factor_weight=0.0)
        combiner.set_weights(bridge_mse=1.0, factor_mse=1.0)
        assert combiner.bridge_weight == pytest.approx(0.5)
        assert combiner.factor_weight == pytest.approx(0.5)

    def test_lower_mse_gets_higher_weight(self):
        combiner = EnsembleCombiner(min_factor_weight=0.0)
        combiner.set_weights(bridge_mse=2.0, factor_mse=0.5)
        assert combiner.factor_weight > combiner.bridge_weight

    def test_combine_weighted_average(self):
        combiner = EnsembleCombiner(min_factor_weight=0.0)
        combiner.set_weights(bridge_mse=1.0, factor_mse=1.0)
        result = combiner.combine(bridge_forecast=3.0, factor_forecast=1.0)
        assert result == pytest.approx(2.0)

    def test_fallback_when_one_is_nan(self):
        combiner = EnsembleCombiner()
        combiner.set_weights(bridge_mse=1.0, factor_mse=1.0)
        assert combiner.combine(bridge_forecast=3.0, factor_forecast=np.nan) == 3.0
        assert combiner.combine(bridge_forecast=np.nan, factor_forecast=2.0) == 2.0

    def test_combine_samples(self):
        # combine_samples now builds a weighted MIXTURE (not an element-wise average),
        # so the interval reflects model disagreement. With equal weights the mixture
        # is the union of both arrays: ~same overall mean, wider spread.
        combiner = EnsembleCombiner(min_factor_weight=0.0)
        combiner.set_weights(bridge_mse=1.0, factor_mse=1.0)
        bridge_samples = np.array([2.0, 3.0, 4.0])
        factor_samples = np.array([1.0, 2.0, 3.0])
        result = combiner.combine_samples(bridge_samples, factor_samples)
        # mixture length ~= input length (subject to weight rounding)
        assert 2 <= len(result) <= 6
        assert abs(result.mean() - 2.5) < 0.7
        assert result.min() <= 2.0 and result.max() >= 3.0

    def test_min_factor_weight_floor(self):
        combiner = EnsembleCombiner(min_factor_weight=0.80)
        # Even with equal MSE (which would give 50/50), factor floor kicks in
        combiner.set_weights(bridge_mse=1.0, factor_mse=1.0)
        assert combiner.factor_weight == pytest.approx(0.80)
        assert combiner.bridge_weight == pytest.approx(0.20)

    def test_factor_weight_above_floor_not_clamped(self):
        combiner = EnsembleCombiner(min_factor_weight=0.80)
        # Bridge MSE much worse → factor should naturally exceed 80%
        combiner.set_weights(bridge_mse=10.0, factor_mse=1.0)
        assert combiner.factor_weight > 0.80


def test_set_weights_skill_concentrates_on_best():
    from gdp.models.ensemble import EnsembleCombiner
    ec = EnsembleCombiner()
    # kalman MSE much lower than factor -> kalman should get nearly all weight
    ec.set_weights_skill({"factor": 6.9, "kalman": 2.4}, power=3)
    assert ec.kalman_weight > 0.9
    assert ec.bridge_weight == 0.0
    assert abs(ec.bridge_weight + ec.factor_weight + ec.kalman_weight - 1.0) < 1e-9


def test_set_weights_skill_handles_missing_models():
    from gdp.models.ensemble import EnsembleCombiner
    ec = EnsembleCombiner()
    ec.set_weights_skill({"kalman": 2.0}, power=3)  # only kalman available
    assert ec.kalman_weight == 1.0
    assert ec.factor_weight == 0.0


def test_set_weights_skill_empty_falls_back_equal():
    from gdp.models.ensemble import EnsembleCombiner
    ec = EnsembleCombiner()
    ec.set_weights_skill({}, power=3)
    assert abs(ec.kalman_weight - 1/3) < 1e-9


def test_combine_three_samples_drops_nan_model():
    import numpy as np
    from gdp.models.ensemble import EnsembleCombiner
    ec = EnsembleCombiner()
    ec.set_weights_skill({"factor": 6.9, "kalman": 2.4}, power=3)  # bridge weight 0
    bridge = np.full(1000, np.nan)              # bridge unavailable
    factor = np.full(1000, 2.0)
    kalman = np.full(1000, 3.0)
    out = ec.combine_three_samples(bridge, factor, kalman)
    assert not np.any(np.isnan(out))            # NaN bridge must not poison
    assert 2.0 <= out.mean() <= 3.0             # blend of the two available


def test_mixture_interval_widens_with_disagreement():
    import numpy as np
    from gdp.models.ensemble import EnsembleCombiner
    rng = np.random.default_rng(0)
    ec = EnsembleCombiner()
    ec.set_weights_skill({"factor": 3.0, "kalman": 3.0}, power=1)  # equal weights
    resid = rng.normal(0, 1.0, 4000)
    # models AGREE (both ~2.0)
    agree = ec.combine_three_samples(np.full(4000, np.nan), 2.0 + resid, 2.1 + resid)
    # models DISAGREE (1.0 vs 4.0) — same within-model residuals
    disagree = ec.combine_three_samples(np.full(4000, np.nan), 1.0 + resid, 4.0 + resid)
    w_agree = np.percentile(agree, 95) - np.percentile(agree, 5)
    w_disagree = np.percentile(disagree, 95) - np.percentile(disagree, 5)
    assert w_disagree > w_agree * 1.3  # disagreement must widen the interval


def test_two_model_path_renormalizes_weight_left_by_missing_kalman():
    ec = EnsembleCombiner()
    ec.bridge_weight, ec.factor_weight, ec.kalman_weight = .1, .2, .7
    assert ec.combine(4., 1.) == pytest.approx(2.)
    assert ec.combine_three(4., 1., np.nan) == pytest.approx(2.)
    assert ec.combine_samples(np.full(300, 4.), np.full(300, 1.)).mean() == pytest.approx(2.)
    assert (ec.bridge_weight, ec.factor_weight, ec.kalman_weight) == (.1, .2, .7)


@pytest.mark.parametrize('mask', range(8))
def test_joint_point_distribution_membership_for_every_model_subset(mask):
    ec = EnsembleCombiner()
    ec.bridge_weight, ec.factor_weight, ec.kalman_weight = .2, .3, .5
    names = ['bridge', 'factor', 'kalman']
    points = {name: value if mask & (1 << i) else np.nan
              for i, (name, value) in enumerate(zip(names, [-1., 2., 4.]))}
    # Deliberately finite stale samples for missing point models: excluded.
    samples = dict(zip(names, [np.full(3000, v) for v in [-1., 2., 4.]]))
    point, draws, audit = ec.combine_distribution(points, samples)
    assert len(draws) == 3000
    if mask == 0:
        assert np.isnan(point) and np.isnan(draws).all()
        assert audit['distribution_status'] == 'unavailable'
    else:
        assert draws.mean() == pytest.approx(point, abs=5 / 3000)
        assert sum(audit['effective_weights'].values()) == pytest.approx(1.)
        for name in names:
            if not np.isfinite(points[name]):
                assert audit['effective_weights'][name] == 0.


def test_invalid_weights_and_nonfinite_forecasts_have_consistent_fallback():
    ec = EnsembleCombiner()
    ec.bridge_weight, ec.factor_weight, ec.kalman_weight = np.nan, -1., 0.
    point, samples, audit = ec.combine_distribution(
        {'bridge': 1., 'factor': 3., 'kalman': np.inf},
        {'bridge': np.ones(100), 'factor': np.full(100, 3.), 'kalman': np.full(100, 99.)})
    assert point == samples.mean() == 2.
    assert audit['effective_weights'] == {'bridge': .5, 'factor': .5, 'kalman': 0.}
    assert ec.combine(1., np.inf) == 1.


def test_missing_positive_weight_samples_do_not_silently_change_ensemble():
    ec = EnsembleCombiner()
    point, samples, audit = ec.combine_distribution(
        {'bridge': 1., 'factor': 3.},
        {'bridge': np.ones(100), 'factor': np.full(100, np.nan)})
    assert point == 2.
    assert np.isnan(samples).all()
    assert audit['distribution_status'] == 'missing_member_samples'
    assert audit['missing_member_samples'] == ['factor']


def test_mixture_filters_nonfinite_draws_and_preserves_requested_count():
    ec = EnsembleCombiner()
    ec.bridge_weight, ec.factor_weight, ec.kalman_weight = 1/3, 1/3, 1/3
    samples = ec.combine_three_samples(np.array([1., np.nan, np.inf, 1., 1.]),
                                       np.full(5, 2.), np.full(5, 3.))
    assert len(samples) == 5 and np.isfinite(samples).all()
    assert np.unique(samples, return_counts=True)[1].tolist() == [2, 2, 1]


def test_missing_uncertainty_does_not_become_zero_probability():
    from gdp.nowcast.probability import compute_threshold_probs
    assert compute_threshold_probs(np.array([np.nan, np.inf])) == {}
    assert compute_threshold_probs(np.array([np.nan, -1., 3.]))['gt_2'] == .5
