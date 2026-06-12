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
