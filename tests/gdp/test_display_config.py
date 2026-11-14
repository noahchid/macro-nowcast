"""Tests for the display-only GDP component config."""

import dataclasses
from pathlib import Path

import yaml

from gdp.models.bridge_model import ComponentConfig
from gdp.nowcast.display_config import load_display_config, validate_display_config

ROOT = Path(__file__).resolve().parents[2]


def _component_configs():
    with open(ROOT / "src/gdp/config/gdp_components.yaml") as f:
        config = yaml.safe_load(f)
    return {k: ComponentConfig.from_yaml(k, c) for k, c in config["components"].items()}


def test_shipped_display_covers_every_bridge_predictor():
    assert validate_display_config(load_display_config(), _component_configs()) == []


def test_validation_reports_missing_predictor_and_row():
    display = load_display_config()
    predictors = {k: v for k, v in display.predictors.items() if k != "usd_broad"}
    rows = {k: v for k, v in display.rows.items() if k != "government"}
    broken = dataclasses.replace(display, predictors=predictors, rows=rows)
    problems = " | ".join(validate_display_config(broken, _component_configs()))
    assert "usd_broad" in problems
    assert "government" in problems


def test_validation_rejects_unknown_fmt():
    display = load_display_config()
    row = display.rows["government"]
    bad = dataclasses.replace(row.indicators["main"], fmt="bogus")
    rows = {**display.rows, "government": dataclasses.replace(row, indicators={"main": bad})}
    problems = validate_display_config(dataclasses.replace(display, rows=rows), _component_configs())
    assert any("bogus" in p for p in problems)


def test_indicator_falls_back_to_main():
    row = load_display_config().rows["pce_services"]
    assert row.indicator("release_fallback").label == "Payrolls"
