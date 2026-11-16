import copy
from pathlib import Path

import pytest
import yaml

from gdp.nowcast_hf.config import (
    BRIDGE_ROWS, REPLACED_BRIDGE_PREDICTORS, enabled_inputs, load_nowcast_config,
    validate_nowcast_config,
)

COMPONENTS = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "src/gdp/config/gdp_components.yaml").read_text()
)["components"]


def _drop(cfg, row, name):
    rows = dict(cfg.rows)
    r = rows[row]
    rows[row] = type(r)(**{**r.__dict__, "inputs": [i for i in r.inputs if i.name != name]})
    return type(cfg)(rows=rows, weights=cfg.weights, contributions=cfg.contributions)


def test_config_loads_and_validates():
    cfg = load_nowcast_config()
    validate_nowcast_config(cfg)
    assert set(cfg.rows) == set(BRIDGE_ROWS)


def test_config_keeps_every_bridge_predictor():
    cfg = load_nowcast_config()
    for key, comp in COMPONENTS.items():
        names = {p["name"] for p in comp["model"]["predictors"] if p["name"] != "_ar1"}
        names -= REPLACED_BRIDGE_PREDICTORS.get(key, set())
        have = {i.name for i in cfg.rows[key].inputs if i.group == "bridge_monthly"}
        assert names <= have, (key, names - have)
        assert cfg.rows[key].ar_lag == 1


def test_replaced_predictors_are_the_advance_swaps():
    cfg = load_nowcast_config()
    assert REPLACED_BRIDGE_PREDICTORS == {"inventories": {"mfg_sales"}, "net_exports": {"trade_balance_change"}}
    assert {i.group for i in cfg.rows["inventories"].inputs} >= {"advance_inventories"}
    assert "advance_trade" in {i.group for i in cfg.rows["net_exports"].inputs}
    assert cfg.rows["inventories"].ridge_alpha == 5.0
    assert cfg.rows["inventories"].max_abs_coef == 1.0


def test_config_weights_match_forecast_shares_and_contribution_rows():
    cfg = load_nowcast_config()
    for key, w in cfg.weights.items():
        assert w == COMPONENTS[key]["weight"], key
    assert sum(cfg.weights.values()) == pytest.approx(1.03)
    assert cfg.contributions == ("inventories", "net_exports")


def test_tsa_inputs_disabled():
    cfg = load_nowcast_config()
    tsa = [i for r in cfg.rows.values() for i in r.inputs if i.source == "tsa"]
    assert tsa and all(not i.enabled and i.group == "tsa_archive" for i in tsa)
    assert all(i.source != "tsa" for _, i in enabled_inputs(cfg))


def test_validation_rejects_missing_bridge_predictor():
    with pytest.raises(ValueError, match="nonfarm_payrolls"):
        validate_nowcast_config(_drop(load_nowcast_config(), "pce_services", "nonfarm_payrolls"))


def test_validation_rejects_wrong_rows_and_contributions():
    cfg = load_nowcast_config()
    rows = {k: v for k, v in cfg.rows.items() if k != "government"}
    with pytest.raises(ValueError, match="bridge rows"):
        validate_nowcast_config(type(cfg)(rows, cfg.weights, cfg.contributions))
    with pytest.raises(ValueError, match="contribution"):
        validate_nowcast_config(type(cfg)(cfg.rows, cfg.weights, ("inventories",)))


def test_enabled_inputs_gate_drops_groups_but_not_owner_kept():
    cfg = load_nowcast_config()
    base = enabled_inputs(cfg)
    gate = {g: {"keep": False} for g in ("dts", "claims", "bridge_monthly", "capex_surveys", "advance_trade", "advance_inventories")}
    kept = enabled_inputs(cfg, gate)
    groups = {s.group for _, s in kept}
    assert "dts" not in groups and "claims" not in groups
    assert {"bridge_monthly", "capex_surveys", "advance_trade", "advance_inventories"} <= groups
    assert len(kept) < len(base)
    assert enabled_inputs(cfg, {}) == base
