# tests for the shared Phase-1 calibration module (src/calibration.py)
import numpy as np
import pandas as pd
import pytest

from shared.calibration import (
    Calibrator,
    ErrorStore,
    IsotonicLayer,
    MIN_HORIZON_N,
    conformal_interval,
    conformal_quantiles,
    expanding_raw_probs,
    fit_student_t,
    tail_floor,
    threshold_probability,
    validate_calibration,
)


def _store(errors_by_horizon: dict[int, np.ndarray],
           start="2015-01-01", **kwargs) -> ErrorStore:
    records = []
    for h, errs in errors_by_horizon.items():
        dates = pd.date_range(start, periods=len(errs), freq="MS")
        for d, e in zip(dates, errs):
            records.append({"date": d, "horizon": h, "error": float(e)})
    return ErrorStore.from_records(records, **kwargs)


# ── quantile / interval correctness ─────────────────────────────────────────

class TestConformalQuantiles:
    def test_known_order_statistics(self):
        # n=99, errors 1..99: 90% -> alpha/2 = 0.05
        # lower rank = floor(100*0.05) = 5 -> 5; upper = ceil(100*0.95) = 95
        e = np.arange(1.0, 100.0)
        lo, hi = conformal_quantiles(e, confidence=0.90)
        assert lo == 5.0
        assert hi == 95.0

    def test_signed_asymmetry_preserved(self):
        # heavily negative-skewed errors: interval must NOT be centered
        e = np.concatenate([np.full(50, -2.0), np.full(50, 0.1)])
        lo, hi = conformal_interval(3.0, e, confidence=0.90)
        assert lo == pytest.approx(1.0)        # 3.0 - 2.0
        assert hi == pytest.approx(3.1)        # 3.0 + 0.1
        assert (3.0 - lo) != pytest.approx(hi - 3.0)

    def test_interval_widens_with_confidence(self):
        rng = np.random.default_rng(0)
        e = rng.normal(0, 1, 500)
        lo90, hi90 = conformal_interval(0.0, e, 0.90)
        lo80, hi80 = conformal_interval(0.0, e, 0.80)
        assert hi90 - lo90 > hi80 - lo80

    def test_nan_forecast_or_empty_errors(self):
        assert np.isnan(conformal_interval(np.nan, np.ones(50))[0])
        assert np.isnan(conformal_interval(1.0, np.array([]))[0])

    def test_vol_scale_widens(self):
        e = np.linspace(-1, 1, 100)
        lo1, hi1 = conformal_interval(0.0, e, 0.90, vol_scale=1.0)
        lo2, hi2 = conformal_interval(0.0, e, 0.90, vol_scale=2.0)
        assert (hi2 - lo2) == pytest.approx(2 * (hi1 - lo1))


# ── small-sample fallbacks ───────────────────────────────────────────────────

class TestSmallSampleFallbacks:
    def test_own_horizon_used_when_large(self):
        store = _store({1: np.full(40, 0.5), 2: np.full(40, 5.0)})
        e = store.select(1)
        assert np.allclose(e, 0.5)

    def test_adjacent_pooling_when_small(self):
        store = _store({1: np.full(10, 0.5), 2: np.full(25, 1.0)})
        e = store.select(1)  # 10 < 30 -> pool h in {0,1,2} -> 35 errors
        assert len(e) == 35

    def test_sqrt_h_all_horizon_fallback(self):
        # n too small even pooled for h=5 (only h=1 errors exist far away)
        store = _store({1: np.full(20, 1.0)})
        e5 = store.select(5)
        e1_pooled = store.select(1)
        # h=5 falls back to all errors scaled by sqrt(5 / h_bar=1)
        assert np.allclose(e5, np.sqrt(5.0))
        # h=1 pools adjacent (still < 30) then falls back unscaled
        assert np.allclose(e1_pooled, 1.0)

    def test_fallback_intervals_widen_with_horizon(self):
        store = _store({1: np.linspace(-1, 1, 20)})
        lo2, hi2 = conformal_interval(0.0, store.select(2), 0.90)
        lo4, hi4 = conformal_interval(0.0, store.select(4), 0.90)
        assert hi4 - lo4 > hi2 - lo2

    def test_empty_store(self):
        store = ErrorStore(pd.DataFrame(columns=ErrorStore.COLUMNS))
        assert len(store.select(1)) == 0


# ── vol conditioning ─────────────────────────────────────────────────────────

class TestVolConditioning:
    def test_identity_below_min_n(self):
        store = _store({1: np.random.default_rng(0).normal(0, 1, 79)})
        assert store.vol_scale() == 1.0

    def test_high_recent_vol_scales_up_and_clips(self):
        calm = np.random.default_rng(0).normal(0, 0.2, 100)
        wild = np.random.default_rng(1).normal(0, 5.0, 24)
        store = _store({1: np.concatenate([calm, wild])})
        assert store.vol_scale() == 2.0  # clipped at the spec ceiling

    def test_low_recent_vol_clips_at_floor(self):
        wild = np.random.default_rng(0).normal(0, 5.0, 100)
        calm = np.random.default_rng(1).normal(0, 0.01, 24)
        store = _store({1: np.concatenate([wild, calm])})
        assert store.vol_scale() == 0.6

    def test_as_of_excludes_future(self):
        store = _store({1: np.random.default_rng(0).normal(0, 1, 120)},
                       start="2015-01-01")
        # as_of before most data -> fewer than MIN_VOL_N visible -> 1.0
        assert store.vol_scale(as_of="2016-01-01") == 1.0


# ── threshold probabilities & tail floors ───────────────────────────────────

class TestThresholdProbabilities:
    def test_tail_floor_clamps(self):
        n = 100
        assert tail_floor(0.0, n) == pytest.approx(1 / (2 * n))
        assert tail_floor(1.0, n) == pytest.approx(1 - 1 / (2 * n))
        assert tail_floor(0.5, n) == 0.5

    def test_probability_never_exactly_zero_or_one(self):
        e = np.random.default_rng(0).normal(0, 0.3, 200)
        p_hi = threshold_probability(2.0, e, 50.0)   # absurdly high threshold
        p_lo = threshold_probability(2.0, e, -50.0)  # absurdly low threshold
        assert 0 < p_hi <= 1 / (2 * len(e))
        assert 1 - 1 / (2 * len(e)) <= p_lo < 1

    def test_monotone_in_threshold(self):
        e = np.random.default_rng(0).standard_t(5, 300)
        probs = [threshold_probability(0.0, e, c) for c in (-2, -1, 0, 1, 2)]
        assert all(a >= b for a, b in zip(probs, probs[1:]))

    def test_tails_never_thinner_than_t(self):
        # empirical CDF says P=0 beyond the max error; blend keeps >= t/2 mass
        from scipy.stats import t as student_t
        e = np.random.default_rng(0).normal(0, 1, 200)
        c = e.max() + 3.0
        t_params = fit_student_t(e)
        p = threshold_probability(0.0, e, c, t_params=t_params,
                                  apply_floor=False)
        t_tail = student_t.sf(c, t_params[0], loc=t_params[1],
                              scale=t_params[2])
        assert p >= 0.5 * t_tail

    def test_min_df_floor(self):
        df_, _, _ = fit_student_t(np.random.default_rng(0).normal(0, 1, 30))
        assert df_ >= 3.0

    def test_nan_below_min_n(self):
        assert np.isnan(threshold_probability(1.0, np.ones(5), 0.5))


# ── isotonic layer ───────────────────────────────────────────────────────────

class TestIsotonicLayer:
    def test_identity_below_min_n(self):
        layer = IsotonicLayer(min_n=60)
        layer.fit({2.0: (np.linspace(0, 1, 30), np.zeros(30))})
        assert not layer.is_fitted(2.0)
        assert layer.transform(2.0, 0.7) == 0.7

    def test_fits_and_corrects_bias(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 500)
        y = (rng.uniform(0, 1, 500) < np.clip(p + 0.3, 0, 1)).astype(float)
        layer = IsotonicLayer(min_n=60, shrinkage=1.0).fit({2.0: (p, y)})
        assert layer.is_fitted(2.0)
        assert layer.transform(2.0, 0.4) > 0.4  # outcomes ran hot vs probs

    def test_shrinkage_moves_halfway(self):
        p = np.linspace(0, 1, 200)
        y = (p > 0.5).astype(float)
        pure = IsotonicLayer(min_n=60, shrinkage=1.0).fit({2.0: (p, y)})
        half = IsotonicLayer(min_n=60, shrinkage=0.5).fit({2.0: (p, y)})
        iso_val = pure.transform(2.0, 0.8)
        assert half.transform(2.0, 0.8) == pytest.approx(0.5 * iso_val + 0.5 * 0.8)

    def test_no_leakage_in_expanding_validation(self):
        # Build a frame where the LAST observations would flip the isotonic
        # mapping; the eval row scored at time t must not see them.
        rng = np.random.default_rng(7)
        n = 150
        dates = pd.date_range("2015-01-01", periods=n, freq="MS")
        forecast = np.zeros(n)
        actual = rng.normal(0, 1, n)
        frame = pd.DataFrame({"known_time": dates, "date": dates,
                              "horizon": 1, "forecast": forecast,
                              "actual": actual})
        thresholds = [0.0]
        detail = validate_calibration(frame, thresholds,
                                      eval_start=dates[100], use_vol=False)
        # Recompute one eval row by hand with ONLY past data and compare
        row = detail.iloc[0]
        past = frame[frame["date"] <= row["known_time"]]
        raw_past = expanding_raw_probs(past, thresholds)
        store = ErrorStore(past[["date", "horizon"]].assign(
            error=past["actual"] - past["forecast"]))
        errors = store.select(1, as_of=row["known_time"])
        iso = IsotonicLayer().fit(
            {0.0: (raw_past["prob_0.0"].values, raw_past["outcome_0.0"].values)})
        p = threshold_probability(row["forecast"], errors, 0.0)
        expected = tail_floor(iso.transform(0.0, p), len(errors))
        assert row["cal_prob_0.0"] == pytest.approx(expected, abs=1e-9)


# ── error store persistence / append ────────────────────────────────────────

class TestErrorStore:
    def test_save_load_roundtrip(self, tmp_path):
        store = _store({1: np.arange(5.0), 2: np.arange(5.0) + 10})
        path = tmp_path / "errors.csv"
        store.save(path)
        loaded = ErrorStore.load(path)
        pd.testing.assert_frame_equal(
            store.frame.sort_values(["horizon", "date"]).reset_index(drop=True),
            loaded.frame.sort_values(["horizon", "date"]).reset_index(drop=True))

    def test_append_dedup(self):
        store = _store({1: np.arange(5.0)})
        n0 = store.n()
        store.append("2030-01-01", 1, 0.25)
        assert store.n() == n0 + 1
        store.append("2030-01-01", 1, 0.75)  # same key -> replace
        assert store.n() == n0 + 1
        assert store.frame.iloc[-1]["error"] == 0.75

    def test_exclude_windows(self):
        store = _store({1: np.ones(36)}, start="2019-06-01",
                       exclude_windows=[("2020-03-01", "2021-06-01")])
        dates = store.frame["date"]
        assert not ((dates >= "2020-03-01") & (dates <= "2021-06-01")).any()
        assert store.n() == 36 - 16  # 16 months excluded

    def test_as_of_filtering(self):
        store = _store({1: np.ones(24)}, start="2020-01-01")
        assert len(store.select(1, as_of="2020-06-01", min_n=1)) == 6


# ── end-to-end coverage sanity on synthetic data ────────────────────────────

class TestEndToEndCoverage:
    def test_synthetic_coverage_near_nominal(self):
        rng = np.random.default_rng(42)
        n_train, n_test = 400, 400
        # asymmetric, fat-tailed errors
        train_err = rng.standard_t(4, n_train) * 0.4 + 0.15
        store = _store({1: train_err})
        cal = Calibrator(store=store, use_vol=False)

        covered = 0
        for _ in range(n_test):
            fc = rng.normal(2.5, 0.5)
            actual = fc + rng.standard_t(4) * 0.4 + 0.15
            lo, hi = cal.interval(fc, 1, confidence=0.90)
            covered += int(lo <= actual <= hi)
        coverage = covered / n_test
        assert 0.85 <= coverage <= 0.95

    def test_synthetic_probabilities_calibrated(self):
        rng = np.random.default_rng(1)
        train_err = rng.normal(0, 0.5, 300)
        store = _store({1: train_err})
        cal = Calibrator(store=store, use_vol=False)
        # P(y > fc) should be ~0.5 for unbiased errors
        probs = cal.threshold_probs(2.0, 1, [2.0])
        assert probs[2.0] == pytest.approx(0.5, abs=0.07)

    def test_calibrator_interval_horizon_aware(self):
        rng = np.random.default_rng(2)
        store = _store({1: rng.normal(0, 0.2, 60),
                        2: rng.normal(0, 0.6, 60),
                        3: rng.normal(0, 1.0, 60)})
        cal = Calibrator(store=store, use_vol=False)
        widths = []
        for h in (1, 2, 3):
            lo, hi = cal.interval(2.0, h)
            widths.append(hi - lo)
        assert widths[0] < widths[1] < widths[2]

    def test_calibrator_pickle_roundtrip(self, tmp_path):
        import pickle
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 1, 100)
        y = (rng.uniform(0, 1, 100) < p).astype(float)
        cal = Calibrator(store=_store({1: rng.normal(0, 1, 100)}),
                         isotonic=IsotonicLayer().fit({2.0: (p, y)}))
        blob = pickle.dumps(cal)
        cal2 = pickle.loads(blob)
        assert cal2.interval(1.0, 1) == cal.interval(1.0, 1)
        assert cal2.threshold_probs(1.0, 1, [2.0]) == cal.threshold_probs(1.0, 1, [2.0])
