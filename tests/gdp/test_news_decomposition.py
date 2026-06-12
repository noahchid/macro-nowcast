"""Tests for nowcast news decomposition."""

import pytest
from gdp.nowcast.news_decomposition import NewsItem, compute_news_items


class TestNewsDecomposition:
    def test_identifies_changed_components(self):
        today = {"pce_goods": 2.0, "pce_services": 1.5, "government": 0.5}
        yesterday = {"pce_goods": 1.8, "pce_services": 1.5, "government": 0.5}
        weights = {"pce_goods": 0.23, "pce_services": 0.45, "government": 0.17}
        news = compute_news_items(today, yesterday, weights)
        assert len(news) == 1
        assert news[0].component == "pce_goods"
        assert news[0].change == pytest.approx(0.2)

    def test_no_news_when_unchanged(self):
        today = {"a": 1.0, "b": 2.0}
        yesterday = {"a": 1.0, "b": 2.0}
        weights = {"a": 0.5, "b": 0.5}
        news = compute_news_items(today, yesterday, weights)
        assert len(news) == 0

    def test_contribution_uses_weight(self):
        today = {"a": 3.0}
        yesterday = {"a": 1.0}
        weights = {"a": 0.5}
        news = compute_news_items(today, yesterday, weights)
        assert news[0].contribution == pytest.approx(1.0)  # 0.5 * 2.0
