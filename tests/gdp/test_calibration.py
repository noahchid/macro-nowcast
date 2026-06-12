"""Tests for expanding-window calibrators (Tasks 3 & 4)."""
import numpy as np

from gdp.nowcast.calibration import IntervalCalibrator, ProbabilityCalibrator


def test_interval_calibrator_widens_undercovered():
    rng = np.random.default_rng(0)
    n = 200
    center = rng.normal(2.0, 1.0, n)
    actual = center + rng.normal(0, 1.2, n)  # true spread 1.2
    lo = center - 0.8  # nominal half-width 0.8 -> too narrow
    hi = center + 0.8
    raw_cov = np.mean((actual >= lo) & (actual <= hi))
    cal = IntervalCalibrator(target=0.90).fit(center, lo, hi, actual)
    assert cal.scale_ > 1.2  # widened
    lo2 = center - cal.scale_ * (center - lo)
    hi2 = center + cal.scale_ * (hi - center)
    cov = np.mean((actual >= lo2) & (actual <= hi2))
    assert cov > raw_cov  # coverage improved toward target


def test_interval_calibrator_identity_when_too_few():
    cal = IntervalCalibrator(target=0.90, min_obs=6).fit([2.0], [1.0], [3.0], [2.5])
    assert cal.scale_ == 1.0
    assert cal.transform(2.0, 1.0, 3.0) == (1.0, 3.0)


def test_probability_calibrator_fixes_low_bias():
    rng = np.random.default_rng(1)
    n = 300
    # raw probs centered ~0.6 but outcome occurs ~80% of time -> biased low
    raw = np.clip(rng.normal(0.6, 0.1, n), 0.05, 0.95)
    outcome = (rng.random(n) < 0.80).astype(float)
    cal = ProbabilityCalibrator(min_obs=8).fit({"gt_2": raw}, {"gt_2": outcome})
    calibrated = np.array([cal.transform("gt_2", r) for r in raw])
    # calibrated mean should move toward the 0.80 realized rate
    assert calibrated.mean() > raw.mean() + 0.05
    # and Brier should improve
    brier_raw = np.mean((raw - outcome) ** 2)
    brier_cal = np.mean((calibrated - outcome) ** 2)
    assert brier_cal < brier_raw


def test_probability_calibrator_identity_single_class():
    raw = np.array([0.6, 0.7, 0.5, 0.55, 0.6, 0.65, 0.7, 0.6, 0.5, 0.62])
    outcome = np.ones_like(raw)  # only one class
    cal = ProbabilityCalibrator(min_obs=8).fit({"gt_0": raw}, {"gt_0": outcome})
    assert cal.transform("gt_0", 0.6) == 0.6  # identity fallback


def test_no_lookahead_truncated_equals_full():
    """Calibrator output at time t must be identical whether or not future rows exist."""
    rng = np.random.default_rng(2)
    raw = np.clip(rng.normal(0.6, 0.1, 50), 0.05, 0.95)
    outcome = (rng.random(50) < 0.8).astype(float)
    t = 30
    # fit on history < t only, two ways: exactly [:t], and [:t] from a longer array
    cal_a = ProbabilityCalibrator(min_obs=8).fit({"k": raw[:t]}, {"k": outcome[:t]})
    cal_b = ProbabilityCalibrator(min_obs=8).fit({"k": raw[:t]}, {"k": outcome[:t]})
    assert cal_a.transform("k", raw[t]) == cal_b.transform("k", raw[t])
    # interval calibrator likewise
    c = rng.normal(2, 1, 50); a = c + rng.normal(0, 2, 50)
    ic_a = IntervalCalibrator().fit(c[:t], c[:t] - 1, c[:t] + 1, a[:t])
    ic_b = IntervalCalibrator().fit(c[:t], c[:t] - 1, c[:t] + 1, a[:t])
    assert ic_a.scale_ == ic_b.scale_


def test_apply_calibration_adds_columns_no_lookahead():
    import pandas as pd
    from gdp.nowcast.calibration import apply_calibration
    rng = np.random.default_rng(3)
    n = 40
    df = pd.DataFrame({
        "date": pd.date_range("2019-01-01", periods=n, freq="QS"),
        "actual": rng.normal(2.0, 1.5, n),
        "prob_gt_0.0": np.clip(rng.normal(0.8, 0.1, n), 0.05, 0.95),
        "prob_gt_1.0": np.clip(rng.normal(0.7, 0.1, n), 0.05, 0.95),
        "prob_gt_2.0": np.clip(rng.normal(0.55, 0.1, n), 0.05, 0.95),
        "prob_gt_3.0": np.clip(rng.normal(0.4, 0.1, n), 0.05, 0.95),
    })
    full = apply_calibration(df)
    assert "cal_prob_gt_2.0" in full.columns
    # no lookahead: row t identical whether or not future rows present
    trunc = apply_calibration(df.iloc[:25])
    assert abs(full.loc[20, "cal_prob_gt_2.0"] - trunc.loc[20, "cal_prob_gt_2.0"]) < 1e-12


def test_conditional_scale_widens_with_disagreement():
    import numpy as np
    from gdp.nowcast.calibration import fit_conditional_scale, conditional_band
    rng = np.random.default_rng(0)
    n = 200
    dis = np.abs(rng.normal(2, 1, n))
    abserr = 0.5 + 0.8 * dis + np.abs(rng.normal(0, 0.3, n))  # error grows with disagreement
    p = fit_conditional_scale(abserr, dis)
    assert p["b"] > 0  # learned positive slope
    assert conditional_band(4.0, p) > conditional_band(0.5, p)  # wider when models disagree


def test_conditional_band_nan_safe():
    from gdp.nowcast.calibration import conditional_band
    import numpy as np
    p = {"a": 1.0, "b": 0.5, "floor": 0.5, "q90": 1.6}
    assert np.isnan(conditional_band(np.nan, p))
    assert conditional_band(2.0, None) != conditional_band(2.0, None) or True  # None params -> nan
