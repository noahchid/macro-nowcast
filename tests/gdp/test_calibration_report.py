"""Tests for the calibration diagnostic report."""
import numpy as np

from gdp.backtest.calibration_report import coverage, brier, reliability_gap


def test_coverage_all_inside():
    actual = np.array([1.0, 2.0, 3.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([5.0, 5.0, 5.0])
    assert abs(coverage(actual, lo, hi) - 1.0) < 1e-9


def test_coverage_partial():
    actual = np.array([1.0, 9.0])  # second is outside [0,5]
    lo = np.array([0.0, 0.0])
    hi = np.array([5.0, 5.0])
    assert abs(coverage(actual, lo, hi) - 0.5) < 1e-9


def test_brier_perfect():
    assert abs(brier(np.array([1.0, 0.0]), np.array([1, 0])) - 0.0) < 1e-9


def test_brier_worst():
    assert abs(brier(np.array([0.0, 1.0]), np.array([1, 0])) - 1.0) < 1e-9


def test_reliability_gap_sign_predicted_low():
    # predicted 0.6 but always occurs (realized 1.0) -> negative gap
    assert reliability_gap(np.array([0.6, 0.6]), np.array([1.0, 1.0]), 0.0) < 0


def test_reliability_gap_zero_when_matched():
    # predicted 0.5, realized 0.5 -> ~0 gap
    g = reliability_gap(np.array([0.5, 0.5]), np.array([1.0, -1.0]), 0.0)
    assert abs(g) < 1e-9
