"""Tests for configuration loading and validation."""

import yaml
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "src" / "labor" / "config"


class TestTargetsConfig:
    def test_loads_valid_yaml(self):
        with open(CONFIG_DIR / "targets.yaml") as f:
            config = yaml.safe_load(f)
        assert "targets" in config

    def test_has_three_targets(self):
        with open(CONFIG_DIR / "targets.yaml") as f:
            config = yaml.safe_load(f)
        targets = config["targets"]
        assert set(targets.keys()) == {"icsa", "unemployment", "nfp"}

    def test_each_target_has_required_fields(self):
        with open(CONFIG_DIR / "targets.yaml") as f:
            config = yaml.safe_load(f)
        required = {"label", "fred_id", "frequency", "transform", "model_type",
                     "refit_cadence", "forecast_horizon", "train_start", "train_end",
                     "predictors", "thresholds"}
        for key, target in config["targets"].items():
            missing = required - set(target.keys())
            assert not missing, f"{key} missing fields: {missing}"

    def test_icsa_is_weekly(self):
        with open(CONFIG_DIR / "targets.yaml") as f:
            config = yaml.safe_load(f)
        assert config["targets"]["icsa"]["frequency"] == "weekly"

    def test_monthly_targets_have_bridge_predictor(self):
        with open(CONFIG_DIR / "targets.yaml") as f:
            config = yaml.safe_load(f)
        for key in ("unemployment", "nfp"):
            assert "bridge_predictor" in config["targets"][key]


class TestDailySourcesConfig:
    def test_loads_valid_yaml(self):
        with open(CONFIG_DIR / "daily_sources.yaml") as f:
            config = yaml.safe_load(f)
        assert "daily_fred" in config
        assert "weekly_fred" in config

    def test_has_predictor_target_map(self):
        with open(CONFIG_DIR / "daily_sources.yaml") as f:
            config = yaml.safe_load(f)
        assert "predictor_target_map" in config

    def test_each_series_has_id(self):
        with open(CONFIG_DIR / "daily_sources.yaml") as f:
            config = yaml.safe_load(f)
        for section in ("daily_fred", "weekly_fred"):
            for name, spec in config[section].items():
                assert "id" in spec, f"{name} missing FRED id"
