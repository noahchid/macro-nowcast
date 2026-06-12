"""Tests for BEA NIPA API fetcher — parsing logic only (no API calls)."""

import pandas as pd
import pytest

from gdp.data.bea_fetcher import parse_nipa_response, compute_component_growth


class TestParseNipaResponse:
    def test_parses_valid_response(self):
        mock_data = [
            {"TimePeriod": "2024Q1", "LineNumber": "1", "DataValue": "20000.0",
             "LineDescription": "Gross domestic product"},
            {"TimePeriod": "2024Q2", "LineNumber": "1", "DataValue": "20100.0",
             "LineDescription": "Gross domestic product"},
            {"TimePeriod": "2024Q1", "LineNumber": "3", "DataValue": "14000.0",
             "LineDescription": "Personal consumption expenditures: Goods"},
            {"TimePeriod": "2024Q2", "LineNumber": "3", "DataValue": "14050.0",
             "LineDescription": "Personal consumption expenditures: Goods"},
        ]
        df = parse_nipa_response(mock_data)
        assert "line_1" in df.columns
        assert "line_3" in df.columns
        assert len(df) == 2
        assert df.loc["2024-01-01", "line_1"] == 20000.0

    def test_handles_comma_in_values(self):
        mock_data = [
            {"TimePeriod": "2024Q1", "LineNumber": "1", "DataValue": "20,000.0",
             "LineDescription": "GDP"},
        ]
        df = parse_nipa_response(mock_data)
        assert df.loc["2024-01-01", "line_1"] == 20000.0


class TestComputeComponentGrowth:
    def test_qoq_saar_computation(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="QS")
        levels = pd.DataFrame({
            "line_1": [20000.0, 20100.0, 20200.0, 20300.0],
        }, index=dates)
        growth = compute_component_growth(levels, line_number=1)
        assert abs(growth.iloc[1] - ((20100/20000)**4 - 1) * 100) < 0.01


class TestValidateLineMapping:
    def _descriptions(self):
        return {
            "T10101": {3: "Goods", 6: "Services", 9: "Nonresidential",
                       13: "Residential",
                       22: "Government consumption expenditures and gross investment"},
            "T10102": {14: "Change in private inventories",
                       15: "Net exports of goods and services"},
        }

    def test_correct_mapping_passes(self):
        from gdp.data.bea_fetcher import validate_line_mapping
        components = {
            "pce_goods": {"bea_table": "T10101", "bea_line": 3,
                          "bea_line_description": "Goods"},
            "pce_services": {"bea_table": "T10101", "bea_line": 6,
                             "bea_line_description": "Services"},
            "inventories": {"bea_table": "T10102", "bea_line": 14,
                            "bea_line_description": "Change in private inventories"},
        }
        validate_line_mapping(components, self._descriptions())  # no raise

    def test_renumbered_table_fails_loudly(self):
        from gdp.data.bea_fetcher import validate_line_mapping
        components = {
            # The original bug: line 4 in T10101 is durable goods, not services
            "pce_services": {"bea_table": "T10101", "bea_line": 4,
                             "bea_line_description": "Services"},
        }
        descriptions = self._descriptions()
        descriptions["T10101"][4] = "Durable goods"
        with pytest.raises(ValueError, match="pce_services"):
            validate_line_mapping(components, descriptions)


class TestValidateComponentIdentity:
    def _config(self):
        return {
            "meta": {"exclude_quarters": []},
            "components": {
                "pce_goods": {"weight": 0.23},
                "pce_services": {"weight": 0.45},
                "nonres_fixed_investment": {"weight": 0.14},
                "residential_investment": {"weight": 0.04},
                "government": {"weight": 0.17},
                "inventories": {"weight": 0.01, "units": "contribution"},
                "net_exports": {"weight": -0.03, "units": "contribution"},
            },
        }

    def _frame(self, consistent: bool):
        import numpy as np
        dates = pd.date_range("2015-01-01", periods=20, freq="QS")
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "pce_goods_growth": 2 + rng.normal(0, 2, 20),
            "pce_services_growth": 2 + rng.normal(0, 1, 20),
            "nonres_fixed_investment_growth": 3 + rng.normal(0, 4, 20),
            "residential_investment_growth": 1 + rng.normal(0, 6, 20),
            "government_growth": 1.5 + rng.normal(0, 1.5, 20),
            "inventories_growth": rng.normal(0, 0.8, 20),
            "net_exports_growth": rng.normal(0, 0.7, 20),
        }, index=dates)
        recon = (0.23 * df["pce_goods_growth"]
                 + 0.45 * df["pce_services_growth"]
                 + 0.14 * df["nonres_fixed_investment_growth"]
                 + 0.04 * df["residential_investment_growth"]
                 + 0.17 * df["government_growth"]
                 + df["inventories_growth"]
                 + df["net_exports_growth"])
        if consistent:
            df["gdp_growth"] = recon + rng.normal(0, 0.2, 20)
        else:
            # Simulates a mis-mapped table: components don't add up to GDP
            df["gdp_growth"] = recon + rng.normal(5, 3, 20)
        return df

    def test_consistent_components_pass(self):
        from gdp.data.bea_fetcher import validate_component_identity
        mae = validate_component_identity(self._frame(True), self._config())
        assert mae < 1.0

    def test_mismapped_components_fail(self):
        from gdp.data.bea_fetcher import validate_component_identity
        with pytest.raises(ValueError, match="identity check failed"):
            validate_component_identity(self._frame(False), self._config())
