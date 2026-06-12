"""Tests for GDP component aggregator."""

import numpy as np
import pytest

from gdp.models.aggregator import GDPAggregator
from gdp.models.bridge_model import ComponentConfig


@pytest.fixture
def simple_configs():
    return {
        "a": ComponentConfig(key="a", label="A", bea_line=1, weight=0.6, group="g1",
                             model_type="ar1_only"),
        "b": ComponentConfig(key="b", label="B", bea_line=2, weight=0.4, group="g2",
                             model_type="ar1_only"),
    }


@pytest.fixture
def simple_groups():
    return {"g1": ["a"], "g2": ["b"]}


class TestGDPAggregator:
    def test_headline_weighted_average(self, simple_configs, simple_groups):
        agg = GDPAggregator(simple_configs, simple_groups)
        result = agg.headline({"a": 3.0, "b": 1.0})
        expected = (0.6 * 3.0 + 0.4 * 1.0) / (0.6 + 0.4)
        assert result == pytest.approx(expected)

    def test_headline_handles_nan(self, simple_configs, simple_groups):
        agg = GDPAggregator(simple_configs, simple_groups)
        result = agg.headline({"a": 3.0, "b": np.nan})
        assert result == pytest.approx(3.0)

    def test_contributions_sum_to_headline(self, simple_configs, simple_groups):
        agg = GDPAggregator(simple_configs, simple_groups)
        fcs = {"a": 3.0, "b": 1.0}
        contribs = agg.item_contributions(fcs)
        assert sum(contribs.values()) == pytest.approx(agg.headline(fcs))

    def test_group_subtotals(self, simple_configs, simple_groups):
        agg = GDPAggregator(simple_configs, simple_groups)
        fcs = {"a": 3.0, "b": 1.0}
        subs = agg.group_subtotals(fcs)
        assert subs["g1"] == pytest.approx(3.0)
        assert subs["g2"] == pytest.approx(1.0)
