"""Tests for the GDP error-store glue (gdp/nowcast/error_store.py), whose
quantile/probability math now lives in shared/calibration.py.

Spec-required coverage: quantile correctness, no-leakage of the expanding
isotonic (shared API), tail floors, small-sample fallbacks, end-to-end
coverage sanity on synthetic data.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from gdp.nowcast.error_store import (
    MIN_BUCKET_N,
    OOSCalibrator,
)
from shared.calibration import apply_isotonic, expanding_isotonic


def _rank_interval(errors, level):
    """Reference implementation of the rank-capped conformal interval."""
    e = np.sort(np.asarray(errors, float))
    n = len(e)
    alpha = 1 - level
    k_lo = max(max(1, math.floor(alpha / 2 * (n + 1))), 2)
    k_hi = min(min(n, math.ceil((1 - alpha / 2) * (n + 1))), n - 1)
    return e[k_lo - 1], e[k_hi - 1]


# ---------------------------------------------------------------- intervals
class TestIntervals:
    def test_quantile_correctness(self):
        rng = np.random.default_rng(0)
        errors = rng.normal(0.5, 1.0, 60)
        cal = OOSCalibrator().fit(errors)
        for level in (0.80, 0.90):
            lo_e, hi_e = _rank_interval(errors, level)
            lo, hi = cal.interval(10.0, level=level)
            assert lo == pytest.approx(10.0 + lo_e)
            assert hi == pytest.approx(10.0 + hi_e)

    def test_signed_not_centered(self):
        # all-positive errors (forecast always too low) -> interval entirely
        # above the forecast; bias must NOT be centered away
        errors = np.linspace(0.5, 3.0, 40)
        cal = OOSCalibrator().fit(errors)
        lo, hi = cal.interval(2.0, level=0.80)
        assert lo > 2.0
        assert hi > lo

    def test_outlier_capped(self):
        errors = np.concatenate([np.random.default_rng(1).normal(0, 1, 40), [-50.0]])
        cal = OOSCalibrator().fit(errors)
        lo, _ = cal.interval(0.0, level=0.90)
        assert lo > -50.0  # the single extreme error never sets the band

    def test_coverage_sanity_synthetic(self):
        # end-to-end: fit on 200 iid errors, check 90% coverage on 2000 new draws
        rng = np.random.default_rng(42)
        cal = OOSCalibrator().fit(rng.normal(0.3, 1.2, 200))
        new = rng.normal(0.3, 1.2, 2000)
        lo, hi = cal.interval(0.0, level=0.90)
        cov = np.mean((new >= lo) & (new <= hi))
        assert 0.85 <= cov <= 0.95

    def test_higher_level_wider(self):
        cal = OOSCalibrator().fit(np.random.default_rng(2).normal(0, 1, 80))
        lo80, hi80 = cal.interval(0.0, 0.80)
        lo90, hi90 = cal.interval(0.0, 0.90)
        assert lo90 <= lo80 and hi90 >= hi80


# ------------------------------------------------------------ probabilities
class TestThresholdProbs:
    def test_tail_floor(self):
        errors = np.random.default_rng(3).normal(0, 0.5, 40)
        cal = OOSCalibrator().fit(errors)
        n = cal.n_total
        # threshold far above any possible forecast+error
        p_hi = cal.prob_gt(0.0, 100.0)
        p_lo = cal.prob_gt(0.0, -100.0)
        assert p_hi >= 1.0 / (2 * n)
        assert p_lo <= 1.0 - 1.0 / (2 * n)
        assert 0.0 < p_hi < 1.0 and 0.0 < p_lo < 1.0

    def test_prob_blend_between_emp_and_t(self):
        from scipy import stats
        rng = np.random.default_rng(4)
        errors = rng.normal(0.4, 1.0, 50)
        cal = OOSCalibrator().fit(errors)
        fc, thresh = 2.0, 2.5
        p = cal.prob_gt(fc, thresh)
        p_emp = np.mean(fc + errors > thresh)
        # blended prob must lie between the empirical and t components
        df_, loc, scale = stats.t.fit(errors)
        p_t = stats.t.sf(thresh - fc, max(df_, 3.0), loc=loc, scale=scale)
        assert min(p_emp, p_t) - 0.1 <= p <= max(p_emp, p_t) + 0.1

    def test_prob_monotone_in_threshold(self):
        cal = OOSCalibrator().fit(np.random.default_rng(5).normal(0, 1, 60))
        probs = [cal.prob_gt(2.0, c) for c in (0.0, 1.0, 2.0, 3.0)]
        assert all(a >= b for a, b in zip(probs, probs[1:]))

    def test_prob_lt_complement(self):
        cal = OOSCalibrator().fit(np.random.default_rng(6).normal(0, 1, 60))
        assert cal.prob_lt(2.0, 0.0) == pytest.approx(1.0 - cal.prob_gt(2.0, 0.0))

    def test_biased_low_forecast_gets_higher_prob(self):
        # positive errors (actuals above forecasts) must push P(y > fc) above 0.5
        errors = np.random.default_rng(7).normal(1.0, 0.8, 60)
        cal = OOSCalibrator().fit(errors)
        assert cal.prob_gt(2.0, 2.0) > 0.6


# ---------------------------------------------------- small-sample fallbacks
class TestSmallSampleFallbacks:
    def test_n_minimum_enforced(self):
        with pytest.raises(ValueError):
            OOSCalibrator().fit([])

    def test_pool_adjacent_horizons(self):
        rng = np.random.default_rng(8)
        errors, horizons = [], []
        for h, n in [(1, 20), (2, 20), (3, 20)]:
            errors += list(rng.normal(0, 1, n))
            horizons += [h] * n
        cal = OOSCalibrator().fit(errors, horizons)
        # h=2 alone has n=20 < 30 -> pooled with adjacent => uses more errors
        pooled, n_native = cal._bucket(2)
        assert n_native == 20
        assert len(pooled) >= MIN_BUCKET_N

    def test_sqrt_h_fallback_for_distant_horizon(self):
        rng = np.random.default_rng(9)
        errors = list(rng.normal(0, 1, 35))
        horizons = [1] * 35
        cal = OOSCalibrator().fit(errors, horizons)
        # horizon 9 has no bucket; falls back to all errors scaled by sqrt(h)
        far, _ = cal._bucket(9)
        near, _ = cal._bucket(1)
        assert np.std(far) > np.std(near)

    def test_untagged_single_bucket(self):
        cal = OOSCalibrator().fit(np.random.default_rng(10).normal(0, 1, 40))
        b, n = cal._bucket(None)
        assert len(b) == 40 and n == 40

    def test_vol_conditioning_gated_by_n(self):
        rng = np.random.default_rng(11)
        # n=40 < VOL_COND_MIN_N: vol flag must have no effect
        e = rng.normal(0, 1, 40)
        on = OOSCalibrator(vol_conditioning=True).fit(e)
        off = OOSCalibrator(vol_conditioning=False).fit(e)
        assert on.interval(0.0, 0.9) == off.interval(0.0, 0.9)

    def test_vol_conditioning_scales_within_clip(self):
        rng = np.random.default_rng(12)
        # calm history, volatile recent window -> wider intervals, <= 2x
        e = np.concatenate([rng.normal(0, 1, 100), rng.normal(0, 5, 24)])
        on = OOSCalibrator(vol_conditioning=True).fit(e)
        off = OOSCalibrator(vol_conditioning=False).fit(e)
        lo_on, hi_on = on.interval(0.0, 0.9)
        lo_off, hi_off = off.interval(0.0, 0.9)
        assert (hi_on - lo_on) > (hi_off - lo_off)
        assert (hi_on - lo_on) <= 2.0 * (hi_off - lo_off) + 1e-9


# ------------------------------------------------------------------ isotonic
class TestIsotonic:
    # GDP itself skips the isotonic layer (n too small) but the shared
    # implementation it would use must stay monotone and leakage-free.
    def test_fit_is_monotone_and_calibrating(self):
        rng = np.random.default_rng(13)
        p = rng.uniform(0, 1, 300)
        y = (rng.uniform(0, 1, 300) < p ** 2).astype(float)  # miscalibrated
        grid = [apply_isotonic(q, p, y, min_obs=60) for q in np.linspace(0.05, 0.95, 19)]
        assert np.all(np.diff(grid) >= -1e-9)
        # isotonic map should pull a mid probability toward p**2
        assert apply_isotonic(0.5, p, y, min_obs=60) < 0.5

    def test_expanding_isotonic_no_leakage(self):
        rng = np.random.default_rng(14)
        p = rng.uniform(0, 1, 120)
        y = (rng.uniform(0, 1, 120) < p).astype(float)
        out_a = expanding_isotonic(p, y, min_obs=60)
        # changing FUTURE outcomes must not change earlier calibrated values
        y2 = y.copy()
        y2[100:] = 1 - y2[100:]
        out_b = expanding_isotonic(p, y2, min_obs=60)
        np.testing.assert_allclose(out_a[:100], out_b[:100])
        # entries before min_obs pass through unchanged
        np.testing.assert_allclose(out_a[:60], p[:60])


# --------------------------------------------------------------- persistence
class TestPersistence:
    def test_round_trip(self, tmp_path):
        rng = np.random.default_rng(15)
        cal = OOSCalibrator(vol_conditioning=False).fit(rng.normal(0.3, 1, 45))
        path = tmp_path / "store.json"
        cal.save(path)
        loaded = OOSCalibrator.load(path)
        assert loaded.interval(1.0, 0.9) == cal.interval(1.0, 0.9)
        assert loaded.prob_gt(1.0, 2.0) == pytest.approx(cal.prob_gt(1.0, 2.0))
        # JSON is valid and schema-tagged
        d = json.loads(path.read_text())
        assert d["schema"] == "oos_calibrator/1"

    def test_append_error_recap_path(self):
        cal = OOSCalibrator().fit(np.zeros(35) + 0.1)
        n0 = cal.n_total
        cal.append_error(1.5)
        assert cal.n_total == n0 + 1
        cal.append_error(np.nan)  # ignored
        assert cal.n_total == n0 + 1


# ------------------------------------------------------------ GDP error store
class TestGDPErrorStore:
    def _write_csv(self, tmp_path):
        dates = pd.date_range("2015-01-01", periods=40, freq="QS")
        rng = np.random.default_rng(16)
        df = pd.DataFrame({
            "date": dates,
            "actual": rng.normal(2, 1.5, 40),
            "ensemble_fc": rng.normal(2, 1.0, 40),
        })
        df["ensemble_error"] = df["actual"] - df["ensemble_fc"]
        # make the COVID rows extreme — they must be excluded
        covid = df["date"].isin(pd.to_datetime(
            ["2020-01-01", "2020-04-01", "2020-07-01"]))
        df.loc[covid, "ensemble_error"] = 99.0
        path = tmp_path / "wf.csv"
        df.to_csv(path, index=False)
        return path

    def test_build_excludes_covid(self, tmp_path):
        from gdp.nowcast.error_store import build_calibrator
        cal = build_calibrator(csv_path=self._write_csv(tmp_path))
        assert cal.n_total == 37
        assert all(e != 99.0 for e in cal.errors_[None])

    def test_before_date_restriction(self, tmp_path):
        from gdp.nowcast.error_store import build_calibrator
        path = self._write_csv(tmp_path)
        cal = build_calibrator(csv_path=path, before_date="2020-01-01")
        assert cal.n_total == 20  # 2015Q1..2019Q4

    def test_rebuild_and_load(self, tmp_path):
        from gdp.nowcast.error_store import load_calibrator, rebuild_store
        csv = self._write_csv(tmp_path)
        store = tmp_path / "store.json"
        cal = rebuild_store(csv_path=csv, store_path=store)
        assert store.exists()
        loaded = load_calibrator(store_path=store)
        assert loaded.interval(0.0, 0.9) == cal.interval(0.0, 0.9)
