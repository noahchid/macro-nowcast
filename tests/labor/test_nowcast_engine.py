"""Tests for the daily nowcast engine."""
import numpy as np
import pandas as pd
import pytest
from labor.nowcast.daily_engine import DailyNowcastEngine, NowcastResult

class TestDailyNowcastEngine:
    def test_current_month_label(self):
        label = DailyNowcastEngine._current_month_label(pd.Timestamp("2026-04-15"))
        assert label == "2026-04"

    def test_current_week_label(self):
        label = DailyNowcastEngine._current_week_label(pd.Timestamp("2026-04-06"))
        assert label.startswith("2026-W")

    def test_is_thursday(self):
        assert DailyNowcastEngine._is_thursday(pd.Timestamp("2026-04-09")) is True
        assert DailyNowcastEngine._is_thursday(pd.Timestamp("2026-04-08")) is False
