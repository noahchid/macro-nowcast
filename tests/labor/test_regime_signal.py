"""Tests for labor market regime signal."""

import numpy as np
import pandas as pd
import pytest

from labor.nowcast.regime_signal import (
    compute_trend, compute_sahm_indicator, compute_regime_score,
    compute_nfp_trend, compute_labor_regime, LaborRegimeSignal,
)


class TestComputeTrend:
    def test_rising(self):
        vals = pd.Series([200] * 20 + [250] * 5)
        assert compute_trend(vals, short_window=4, long_window=13) == "rising"

    def test_falling(self):
        vals = pd.Series([250] * 20 + [200] * 5)
        assert compute_trend(vals, short_window=4, long_window=13) == "falling"

    def test_flat(self):
        vals = pd.Series([200] * 25)
        assert compute_trend(vals, short_window=4, long_window=13) == "flat"


class TestSahmIndicator:
    def test_below_threshold(self):
        unemp = pd.Series([3.5] * 12)
        val, dist = compute_sahm_indicator(unemp)
        assert val == pytest.approx(0.0)
        assert dist == pytest.approx(0.5)

    def test_at_threshold(self):
        unemp = pd.Series([3.5] * 9 + [4.0, 4.0, 4.0])
        val, dist = compute_sahm_indicator(unemp)
        assert val == pytest.approx(0.5)
        assert dist == pytest.approx(0.0)

    def test_above_threshold(self):
        unemp = pd.Series([3.5] * 9 + [4.5, 4.5, 4.5])
        val, dist = compute_sahm_indicator(unemp)
        assert val > 0.5
        assert dist < 0.0


class TestNfpTrend:
    def test_accelerating(self):
        nfp = pd.Series([100] * 9 + [200, 200, 200])
        assert compute_nfp_trend(nfp) == "accelerating"

    def test_decelerating(self):
        nfp = pd.Series([200] * 9 + [50, 50, 50])
        assert compute_nfp_trend(nfp) == "decelerating"

    def test_stable(self):
        nfp = pd.Series([150] * 12)
        assert compute_nfp_trend(nfp) == "stable"


class TestRegimeScore:
    def test_expansion(self):
        score, regime, flags = compute_regime_score(
            claims_3m_change_pct=-5.0, sahm_indicator=0.05,
            nfp_trend="stable", nfp_3m_avg=200.0,
        )
        assert regime == "expansion"
        assert score < 0.2
        assert len(flags) == 0

    def test_recession_warning(self):
        score, regime, flags = compute_regime_score(
            claims_3m_change_pct=25.0, sahm_indicator=0.6,
            nfp_trend="decelerating", nfp_3m_avg=-50.0,
        )
        assert regime == "recession_warning"
        assert score >= 0.7
        assert len(flags) >= 3


class TestComputeLaborRegime:
    def test_produces_signal(self):
        dates_w = pd.date_range("2024-01-04", periods=60, freq="W-THU")
        rng = np.random.default_rng(42)
        weekly = pd.DataFrame({"icsa": 220000 + rng.normal(0, 5000, 60)}, index=dates_w)

        dates_m = pd.date_range("2024-01-01", periods=15, freq="MS")
        monthly = pd.DataFrame({
            "unemployment": [3.7] * 15,
            "nfp": [150 + rng.normal(0, 30) for _ in range(15)],
        }, index=dates_m)

        signal = compute_labor_regime(weekly, monthly, pd.Timestamp("2025-03-15"))
        assert isinstance(signal, LaborRegimeSignal)
        assert signal.regime in ("expansion", "softening", "deteriorating", "recession_warning")
        assert 0 <= signal.regime_score <= 1
        assert not np.isnan(signal.claims_latest)
        assert not np.isnan(signal.unemployment_current)
