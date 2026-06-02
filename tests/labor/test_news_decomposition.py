"""Tests for nowcast news decomposition."""
import pytest
from labor.nowcast.news_decomposition import compute_news_items, NewsItem

class TestComputeNews:
    def test_detects_change(self):
        today = {"icsa": 225000, "unemployment": 4.1}
        yesterday = {"icsa": 220000, "unemployment": 4.1}
        news = compute_news_items(today, yesterday, threshold=0.005)
        assert len(news) == 1
        assert news[0].target == "icsa"

    def test_ignores_small_changes(self):
        today = {"icsa": 225000}
        yesterday = {"icsa": 225001}
        news = compute_news_items(today, yesterday, threshold=10)
        assert len(news) == 0

    def test_sorts_by_magnitude(self):
        today = {"icsa": 230000, "unemployment": 4.5}
        yesterday = {"icsa": 225000, "unemployment": 4.1}
        news = compute_news_items(today, yesterday, threshold=0.005)
        assert abs(news[0].change) >= abs(news[1].change)
