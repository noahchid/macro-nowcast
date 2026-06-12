"""Tests for GDP component bridge models."""

import numpy as np
import pandas as pd
import pytest

from gdp.models.bridge_model import ComponentConfig, BridgeModel


class TestComponentConfig:
    def test_from_yaml(self, sample_component_config):
        configs = sample_component_config["components"]
        cfg = ComponentConfig.from_yaml("pce_goods", configs["pce_goods"])
        assert cfg.key == "pce_goods"
        assert cfg.weight == 0.23
        assert cfg.model_type == "multivariate"
        assert len(cfg.predictors) == 3


class TestBridgeModel:
    def test_fit_returns_true_with_sufficient_data(
        self, monthly_indicators, quarterly_gdp_data
    ):
        cfg = ComponentConfig(
            key="pce_goods",
            label="PCE Goods",
            bea_line=3,
            weight=0.23,
            group="consumption",
            model_type="multivariate",
            predictors=[
                {"name": "retail_sales", "lag": 0, "transform": "mom"},
                {"name": "_ar1", "lag": 1},
            ],
        )
        model = BridgeModel(cfg)
        # Bridge monthly to quarterly for predictors
        quarterly_predictors = monthly_indicators.resample("QS").mean()
        # Merge with quarterly GDP
        merged = quarterly_predictors.join(
            quarterly_gdp_data.rename(columns={"gdp_growth_saar": "pce_goods_growth"}),
            how="inner",
        )
        success = model.fit(merged, train_end="2020-01-01")
        assert success is True
        assert model.model is not None

    def test_fit_fallback_with_insufficient_predictors(self, quarterly_gdp_data):
        cfg = ComponentConfig(
            key="pce_goods",
            label="PCE Goods",
            bea_line=3,
            weight=0.23,
            group="consumption",
            model_type="multivariate",
            predictors=[
                {"name": "nonexistent_series", "lag": 0},
                {"name": "_ar1", "lag": 1},
            ],
        )
        model = BridgeModel(cfg)
        df = quarterly_gdp_data.rename(columns={"gdp_growth_saar": "pce_goods_growth"})
        success = model.fit(df, train_end="2020-01-01")
        # Should fall back to AR(1)
        assert success is True
        assert model._using_fallback is True

    def test_predict_returns_float(self, monthly_indicators, quarterly_gdp_data):
        cfg = ComponentConfig(
            key="pce_goods",
            label="PCE Goods",
            bea_line=3,
            weight=0.23,
            group="consumption",
            model_type="ar1_only",
            predictors=[{"name": "_ar1", "lag": 1}],
        )
        model = BridgeModel(cfg)
        df = quarterly_gdp_data.rename(columns={"gdp_growth_saar": "pce_goods_growth"})
        model.fit(df, train_end="2020-01-01")
        val = model.predict_value({"pce_goods_ar1": 2.0})
        assert isinstance(val, float)
        assert not np.isnan(val)

    def test_bootstrap_samples_length(self, quarterly_gdp_data):
        cfg = ComponentConfig(
            key="test",
            label="Test",
            bea_line=1,
            weight=1.0,
            group="test",
            model_type="ar1_only",
            predictors=[{"name": "_ar1", "lag": 1}],
        )
        model = BridgeModel(cfg)
        df = quarterly_gdp_data.rename(columns={"gdp_growth_saar": "test_growth"})
        model.fit(df, train_end="2020-01-01")
        samples = model.bootstrap_samples(2.0, n_boot=1000)
        assert len(samples) == 1000
