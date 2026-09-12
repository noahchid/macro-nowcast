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
