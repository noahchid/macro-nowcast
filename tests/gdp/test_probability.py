"""Tests for threshold probability computation."""

import numpy as np
import pytest

from gdp.nowcast.probability import compute_threshold_probs


class TestThresholdProbs:
    def test_all_above_threshold(self):
        samples = np.array([3.0, 4.0, 5.0, 6.0])
        probs = compute_threshold_probs(samples)
        assert probs["gt_0"] == pytest.approx(1.0)
        assert probs["gt_2"] == pytest.approx(1.0)

    def test_all_below_threshold(self):
        samples = np.array([-2.0, -1.0, 0.5, 1.0])
        probs = compute_threshold_probs(samples)
        assert probs["gt_3"] == pytest.approx(0.0)

    def test_recession_probability(self):
        # Half negative, half positive
        samples = np.array([-1.0, -0.5, 0.5, 1.0])
        probs = compute_threshold_probs(samples)
        assert probs["lt_0"] == pytest.approx(0.5)
