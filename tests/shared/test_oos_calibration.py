"""Tests for the Phase 1 OOS calibration module (shared core + labor wiring)."""
import numpy as np
import pandas as pd
import pytest

from shared.calibration import (
    OOSCalibrator,
    apply_isotonic,
    brier_score,
    conformal_interval,
    empirical_coverage,
    expanding_isotonic,
    signed_error_quantiles,
    t_blend_prob_above,
    tail_floor,
    vol_scale_factor,
    MIN_PER_BUCKET,
    MIN_PROB_N,
    MIN_N_ISOTONIC,
)


# --- Quantile / interval correctness -----------------------------------------

class TestSignedQuantiles:
    def test_symmetric_errors(self):
        e = np.linspace(-100, 100, 201)
        lo, hi = signed_error_quantiles(e, 0.90)
        assert lo == pytest.approx(-90, abs=1)
        assert hi == pytest.approx(90, abs=1)

    def test_signed_not_centered(self):
        """Biased errors must shift the interval asymmetrically (spec: signed
        quantiles, do not center)."""
        e = np.linspace(0, 100, 101)  # strictly positive errors: model underforecasts
        lo, hi = conformal_interval(50.0, e, level=0.90)
        assert lo > 50.0  # whole interval sits above the forecast
        assert hi == pytest.approx(50 + 95, abs=1)

    def test_interval_nan_forecast(self):
        assert conformal_interval(np.nan, np.array([1.0, 2.0])) == (
            pytest.approx(np.nan, nan_ok=True), pytest.approx(np.nan, nan_ok=True))

    def test_empty_errors(self):
        lo, hi = signed_error_quantiles(np.array([]), 0.90)
        assert np.isnan(lo) and np.isnan(hi)


# --- Tail floors --------------------------------------------------------------

class TestTailFloor:
    def test_floor_and_ceiling(self):
        assert tail_floor(0.0, 50) == pytest.approx(0.01)
        assert tail_floor(1.0, 50) == pytest.approx(0.99)
        assert tail_floor(0.5, 50) == pytest.approx(0.5)

    def test_prob_never_zero_or_one(self):
        e = np.random.default_rng(0).normal(0, 10, size=100)
        p_hi = t_blend_prob_above(0.0, e, threshold=-1e9)
        p_lo = t_blend_prob_above(0.0, e, threshold=1e9)
        assert 0 < p_lo <= 1 / (2 * 100) + 1e-12
        assert 1 - 1 / (2 * 100) - 1e-12 <= p_hi < 1

    def test_t_blend_tails_not_thinner_than_t(self):
        """Far-tail probability must keep at least half the Student-t mass."""
        rng = np.random.default_rng(1)
        e = rng.standard_t(df=4, size=200) * 50
        from shared.calibration import fit_t_params
        from scipy import stats
        df, loc, scale = fit_t_params(e)
        c = float(np.max(e)) + 200  # beyond every empirical point
        p_t = stats.t.sf((c - 0 - loc) / scale, df)
        p = t_blend_prob_above(0.0, e, c)
        assert p >= min(0.5 * p_t, 1 / (2 * len(e))) - 1e-12


# --- Vol-conditioning ----------------------------------------------------------

class TestVolConditioning:
    def test_identity_below_min_n(self):
        e = np.random.default_rng(2).normal(0, 1, size=79)
        assert vol_scale_factor(e) == 1.0

    def test_clip_range(self):
        rng = np.random.default_rng(3)
        calm = np.concatenate([rng.normal(0, 100, 80), rng.normal(0, 1, 24)])
        wild = np.concatenate([rng.normal(0, 1, 80), rng.normal(0, 100, 24)])
        assert vol_scale_factor(calm) == pytest.approx(0.6)  # clipped at floor
        assert vol_scale_factor(wild) == pytest.approx(2.0)  # clipped at cap

    def test_interval_narrows_in_calm_regime(self):
        rng = np.random.default_rng(4)
        e = np.concatenate([rng.normal(0, 100, 80), rng.normal(0, 10, 24)])
        cal = OOSCalibrator(e)
        lo_v, hi_v = cal.interval(0.0, 0.90)              # auto: n=104 >= 80
        lo_r, hi_r = cal.interval(0.0, 0.90, vol_condition=False)
        assert (hi_v - lo_v) < (hi_r - lo_r)


# --- Isotonic: correctness and no-leakage --------------------------------------

class TestIsotonic:
    def test_identity_below_min_obs(self):
        p = apply_isotonic(0.3, [0.1] * 59, [0.0] * 59)
        assert p == 0.3

    def test_monotone_and_calibrating(self):
        rng = np.random.default_rng(5)
        true_p = rng.uniform(0, 1, 500)
        raw = np.clip(true_p * 0.5, 0, 1)  # systematically too low
        outcomes = (rng.uniform(0, 1, 500) < true_p).astype(float)
        out_lo = apply_isotonic(0.10, raw, outcomes)
        out_hi = apply_isotonic(0.40, raw, outcomes)
        assert out_hi >= out_lo                      # monotone
        assert out_lo > 0.10                         # corrected upward (raw = p/2)

    def test_expanding_no_leakage(self):
        """The calibrated value at i must not change when later pairs change."""
        rng = np.random.default_rng(6)
        probs = rng.uniform(0, 1, 120)
        outcomes = (rng.uniform(0, 1, 120) < probs).astype(float)
        a = expanding_isotonic(probs, outcomes)
        outcomes2 = outcomes.copy()
        outcomes2[100:] = 1.0 - outcomes2[100:]  # perturb the future
        b = expanding_isotonic(probs, outcomes2)
        np.testing.assert_allclose(a[:101], b[:101])
        # warm-up region is identity
        np.testing.assert_allclose(a[:MIN_N_ISOTONIC], probs[:MIN_N_ISOTONIC])


# --- Small-sample fallbacks -----------------------------------------------------

class TestSmallSampleGuards:
    def test_horizon_bucket_pooling(self):
        rng = np.random.default_rng(7)
        errors = rng.normal(0, 10, 90)
        horizons = np.array([1] * 60 + [2] * 25 + [3] * 5)
        cal = OOSCalibrator(errors, horizons=horizons)
        # h=1 bucket is big enough on its own
        assert cal.n_errors(horizon=1) == 60
        # h=3 has only 5; pooling with h=2 gives 30 -> meets the guard
        assert cal.n_errors(horizon=3) == 30

    def test_sqrt_h_fallback(self):
        rng = np.random.default_rng(8)
        errors = rng.normal(0, 10, 40)
        horizons = np.full(40, 1.0)
        cal = OOSCalibrator(errors, horizons=horizons, min_per_bucket=30)
        lo1, hi1 = cal.interval(0.0, 0.90, horizon=1, vol_condition=False)
        lo9, hi9 = cal.interval(0.0, 0.90, horizon=9, vol_condition=False)
        # distant horizon falls back to all errors scaled by sqrt(9/1) = 3
        assert (hi9 - lo9) == pytest.approx(3 * (hi1 - lo1), rel=1e-9)

    def test_prob_nan_below_min(self):
        cal = OOSCalibrator(np.arange(MIN_PROB_N - 1, dtype=float))
        assert np.isnan(cal.prob_above(0.0, 5.0))

    def test_interval_empty(self):
        cal = OOSCalibrator(np.array([]))
        lo, hi = cal.interval(1.0)
        assert np.isnan(lo) and np.isnan(hi)


# --- End-to-end coverage sanity on synthetic data --------------------------------

class TestSyntheticCoverage:
    def test_coverage_near_nominal(self):
        rng = np.random.default_rng(9)
        n_cal, n_eval = 200, 400
        errors = rng.normal(5, 20, n_cal)         # biased, like a real model
        cal = OOSCalibrator(errors, min_n_vol=10**9)  # no vol-conditioning
        fcs = rng.uniform(-100, 100, n_eval)
        actuals = fcs + rng.normal(5, 20, n_eval)
        los, his = zip(*(cal.interval(f, 0.90) for f in fcs))
        cov = empirical_coverage(actuals, los, his)
        assert 0.85 <= cov <= 0.95

    def test_probability_calibration_synthetic(self):
        rng = np.random.default_rng(10)
        errors = rng.normal(0, 20, 300)
        cal = OOSCalibrator(errors, min_n_vol=10**9)
        fcs = rng.uniform(-50, 50, 500)
        actuals = fcs + rng.normal(0, 20, 500)
        probs = np.array([cal.prob_above(f, 0.0) for f in fcs])
        outcomes = (actuals > 0).astype(float)
        # better than climatology and reasonably sharp
        clim = brier_score(np.full(500, outcomes.mean()), outcomes)
        assert brier_score(probs, outcomes) < clim

    def test_prob_above_below_complement(self):
        e = np.random.default_rng(11).normal(0, 10, 100)
        cal = OOSCalibrator(e)
        pa = cal.prob_above(10.0, 5.0, vol_condition=False)
        pb = cal.prob_below(10.0, 5.0, vol_condition=False)
        assert pa + pb == pytest.approx(1.0, abs=2 / 100)  # up to tail floors


# --- Construction from walk-forward + labor wiring -------------------------------

class TestWiring:
    def test_from_walkforward_excludes_windows(self):
        df = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=40, freq="MS"),
            "forecast": np.zeros(40),
            "actual": np.ones(40),
        })
        cal = OOSCalibrator.from_walkforward(
            df, exclude_windows=(("2020-03-01", "2020-06-30"),))
        assert len(cal.errors) == 36
        assert np.allclose(cal.errors, 1.0)  # actual - forecast

    def test_append_error(self):
        cal = OOSCalibrator(np.zeros(MIN_PER_BUCKET))
        cal.append_error(5.0)
        assert cal.n_errors() == MIN_PER_BUCKET + 1
        cal.append_error(np.nan)  # ignored
        assert cal.n_errors() == MIN_PER_BUCKET + 1

    def test_calibrated_threshold_probs_fallback(self):
        from labor.nowcast.probability import calibrated_threshold_probs
        thresholds = [{"key": "gt_100", "direction": "gt", "value": 100},
                      {"key": "lt_0", "direction": "lt", "value": 0}]
        # no calibrator -> {} so callers fall back to bootstrap
        assert calibrated_threshold_probs(None, 50.0, thresholds) == {}
        cal = OOSCalibrator(np.random.default_rng(12).normal(0, 50, 84))
        probs = calibrated_threshold_probs(cal, 50.0, thresholds)
        assert set(probs) == {"gt_100", "lt_0"}
        assert 0 < probs["gt_100"] < 1 and 0 < probs["lt_0"] < 1
