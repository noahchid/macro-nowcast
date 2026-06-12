"""Tests for dynamic factor model."""

import numpy as np
import pandas as pd
import pytest

from gdp.models.factor_model import FactorModel


class TestFactorModel:
    def test_fit_extracts_factors(self, monthly_indicators, quarterly_gdp_data):
        model = FactorModel(n_factors=3)
        quarterly_indicators = monthly_indicators.resample("QS").mean()
        merged = quarterly_indicators.join(quarterly_gdp_data, how="inner")
        success = model.fit(
            indicator_panel=quarterly_indicators.loc[:"2020-01-01"],
            gdp_growth=quarterly_gdp_data.loc[:"2020-01-01", "gdp_growth_saar"],
        )
        assert success is True
        assert model.n_factors_used == 3

    def test_predict_returns_float(self, monthly_indicators, quarterly_gdp_data):
        model = FactorModel(n_factors=2)
        quarterly_indicators = monthly_indicators.resample("QS").mean()
        model.fit(
            quarterly_indicators.loc[:"2020-01-01"],
            quarterly_gdp_data.loc[:"2020-01-01", "gdp_growth_saar"],
        )
        prediction = model.predict(quarterly_indicators.iloc[-1:])
        assert isinstance(prediction, float)
        assert not np.isnan(prediction)

    def test_residuals_populated_after_fit(self, monthly_indicators, quarterly_gdp_data):
        model = FactorModel(n_factors=2)
        quarterly_indicators = monthly_indicators.resample("QS").mean()
        model.fit(
            quarterly_indicators.loc[:"2020-01-01"],
            quarterly_gdp_data.loc[:"2020-01-01", "gdp_growth_saar"],
        )
        assert len(model.residuals) > 0

    def test_bootstrap_samples_length(self, monthly_indicators, quarterly_gdp_data):
        model = FactorModel(n_factors=2)
        quarterly_indicators = monthly_indicators.resample("QS").mean()
        model.fit(
            quarterly_indicators.loc[:"2020-01-01"],
            quarterly_gdp_data.loc[:"2020-01-01", "gdp_growth_saar"],
        )
        samples = model.bootstrap_samples(2.0, n_boot=500)
        assert len(samples) == 500
