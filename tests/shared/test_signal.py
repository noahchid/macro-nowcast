"""Tests for MacroSignal schema."""
import json
import math
import pytest
from shared.signal import MacroSignal

class TestMacroSignal:
    def test_to_json_roundtrip(self):
        signal = MacroSignal(schema_version="1.0", system="labor_claims", date="2026-04-06",
            target_period="2026-W15", point_estimate=225000, ci_lower=210000, ci_upper=240000,
            probabilities={"gt_250k": 0.15}, news=[], components={})
        json_str = signal.to_json()
        loaded = json.loads(json_str)
        assert loaded["system"] == "labor_claims"
        assert loaded["point_estimate"] == 225000

    def test_save_and_load(self, tmp_path):
        signal = MacroSignal(schema_version="1.0", system="labor_unemployment",
            date="2026-04-06", target_period="2026-04",
            point_estimate=4.1, ci_lower=3.8, ci_upper=4.4)
        path = tmp_path / "test_signal.json"
        signal.save(path)
        loaded = MacroSignal.from_json(path)
        assert loaded.system == "labor_unemployment"
        assert loaded.point_estimate == pytest.approx(4.1)

    def test_nonfinite_values_become_json_null(self):
        signal = MacroSignal(
            schema_version="1.0", system="labor_claims", date="2026-08-10",
            target_period="2026-W33", point_estimate=math.nan,
            ci_lower=float("-inf"), ci_upper=float("inf"),
            probabilities={"bad": math.nan},
            components={"nested": [1.0, math.nan]},
        )
        text = signal.to_json()
        assert "NaN" not in text and "Infinity" not in text
        loaded = json.loads(text)
        assert loaded["point_estimate"] is None
        assert loaded["ci_lower"] is None
        assert loaded["probabilities"]["bad"] is None
        assert loaded["components"]["nested"] == [1.0, None]
