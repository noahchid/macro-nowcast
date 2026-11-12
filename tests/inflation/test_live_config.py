"""
Guards on the live YAML configs: v2 flags are active, the v2 energy
predictors are routable by the daily engine, and the discontinued PPIFCG
predictor is gone.
"""
from inflation.data.daily_fetcher import load_daily_config
from inflation.models.model_registry import load_config, build_item_configs


def test_v2_flags_active():
    meta = load_config().get("meta", {})
    assert meta.get("energy_model_version") == "v2"
    assert meta.get("used_vehicles_model_version") == "v2"


def test_energy_resolves_to_v2_ridge():
    configs = build_item_configs(load_config())
    energy = configs["energy"]
    assert energy.estimator == "ridge"
    names = [p["name"] for p in energy.predictors]
    assert names == ["gasoline_retail_yoy", "nat_gas_yoy", "oil_wti_yoy",
                     "electricity_price_yoy", "_ar1"]
    assert "energy_v2" not in configs


def test_used_vehicles_resolves_to_v2():
    configs = build_item_configs(load_config())
    uv = configs["used_vehicles"]
    assert uv.model_type == "multivariate"
    names = [p["name"] for p in uv.predictors]
    assert names == ["manheim_yoy", "_ar1"]


def test_every_daily_energy_predictor_has_engine_routing():
    """Each daily-source predictor of the active energy model must map to its
    own series in daily_sources.yaml — otherwise the engine cannot feed the
    fitted coefficients and would silently fall back."""
    configs = build_item_configs(load_config())
    pred_map = load_daily_config().get("predictor_item_map", {})
    for pred in configs["energy"].predictors:
        name = pred["name"]
        if name.startswith("_ar") or pred.get("source") != "daily":
            continue
        assert name in pred_map, f"{name} missing from predictor_item_map"
        assert "energy" in pred_map[name].get("items", [])
        assert pred_map[name].get("daily_series")


def test_discontinued_ppifcg_removed():
    config = load_config()
    additional = config.get("additional_fred_series", {})
    ids = {spec.get("id") for spec in additional.values()}
    assert "PPIFCG" not in ids
    assert additional.get("ppi_finished_core", {}).get("id") == "WPSFD4131"

    configs = build_item_configs(config)
    all_pred_names = {
        p["name"] for cfg in configs.values() for p in cfg.predictors
    }
    assert "ppi_finished_goods_yoy" not in all_pred_names
    # apparel kept the successor (validated OOS); other_core_goods dropped it
    apparel_names = [p["name"] for p in configs["apparel"].predictors]
    assert "ppi_finished_core_yoy" in apparel_names
    assert configs["other_core_goods"].model_type == "ar1_only"


def test_daily_predictor_map_lists_only_consuming_items():
    """An item mapped to a daily predictor is refreshed intra-day on that
    predictor, so it must actually use it (#47: dropping ICSA from an item
    requires unmapping it too)."""
    configs = build_item_configs(load_config())
    pred_map = load_daily_config().get("predictor_item_map", {})
    for name, spec in pred_map.items():
        for item in spec.get("items", []):
            used = {p["name"] for p in configs[item].predictors}
            assert name in used, f"{item} is mapped to {name} but does not use it"
