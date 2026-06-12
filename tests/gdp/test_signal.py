"""Tests for MacroSignal schema."""

import json
import pytest

from shared.signal import MacroSignal


class TestMacroSignal:
    def test_to_json_roundtrip(self):
        signal = MacroSignal(
            schema_version="1.0",
            system="gdp",
            date="2026-04-06",
            target_period="2026-Q2",
            point_estimate=2.1,
            ci_lower=0.8,
            ci_upper=3.2,
            probabilities={"gt_0": 0.95, "gt_2": 0.55},
            news=[],
            components={"pce_goods": 0.7},
        )
        json_str = signal.to_json()
        loaded = json.loads(json_str)
        assert loaded["system"] == "gdp"
        assert loaded["point_estimate"] == 2.1

    def test_from_dict(self):
        d = {
            "schema_version": "1.0",
            "system": "gdp",
            "date": "2026-04-06",
            "target_period": "2026-Q2",
            "point_estimate": 2.1,
            "ci_lower": 0.8,
            "ci_upper": 3.2,
            "probabilities": {},
            "news": [],
            "components": {},
        }
        signal = MacroSignal.from_dict(d)
        assert signal.system == "gdp"
