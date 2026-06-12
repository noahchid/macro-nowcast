"""Shared test fixtures for GDP nowcaster tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def quarterly_gdp_data():
    """Synthetic quarterly GDP data for testing."""
    dates = pd.date_range("2005-01-01", "2025-10-01", freq="QS")
    rng = np.random.default_rng(42)
    n = len(dates)
    growth = 2.0 + rng.normal(0, 1.5, n)
    recession_idx = (dates >= "2020-01-01") & (dates <= "2020-06-01")
    growth[recession_idx] = [-5.1, -31.2][:sum(recession_idx)]
    return pd.DataFrame({"gdp_growth_saar": growth}, index=dates)


@pytest.fixture
def monthly_indicators():
    """Synthetic monthly indicator data for testing."""
    dates = pd.date_range("2005-01-01", "2025-12-01", freq="MS")
    rng = np.random.default_rng(42)
    n = len(dates)
    return pd.DataFrame({
        "retail_sales": 100 + np.cumsum(rng.normal(0.3, 1.0, n)),
        "industrial_production": 100 + np.cumsum(rng.normal(0.1, 0.8, n)),
        "nonfarm_payrolls": 140000 + np.cumsum(rng.normal(150, 50, n)),
        "personal_income": 100 + np.cumsum(rng.normal(0.2, 0.5, n)),
        "housing_starts": 1200 + rng.normal(0, 100, n),
        "durable_goods_orders": 250 + rng.normal(0, 10, n),
        "consumer_confidence": 70 + rng.normal(0, 10, n),
        "icsa": 220 + rng.normal(0, 20, n),
    }, index=dates)


@pytest.fixture
def sample_component_config():
    """Minimal component config dict for testing."""
    return {
        "meta": {
            "observation_start": "2005-01-01",
            "train_start": "2005-Q1",
            "oos_start": "2015-Q1",
        },
        "components": {
            "pce_goods": {
                "label": "Personal Consumption - Goods",
                "bea_table": "T10101",
                "bea_line": 3,
                "bea_line_description": "Goods",
                "weight": 0.23,
                "group": "consumption",
                "model": {
                    "type": "multivariate",
                    "predictors": [
                        {"name": "retail_sales", "lag": 0, "transform": "mom"},
                        {"name": "consumer_confidence", "lag": 1},
                        {"name": "_ar1", "lag": 1},
                    ],
                },
            },
            "pce_services": {
                "label": "Personal Consumption - Services",
                "bea_table": "T10101",
                "bea_line": 6,
                "bea_line_description": "Services",
                "weight": 0.45,
                "group": "consumption",
                "model": {
                    "type": "multivariate",
                    "predictors": [
                        {"name": "nonfarm_payrolls", "lag": 0, "transform": "mom"},
                        {"name": "personal_income", "lag": 0, "transform": "mom"},
                        {"name": "_ar1", "lag": 1},
                    ],
                },
            },
        },
    }
