# tests/used_mv_v2/test_version_selector.py
from inflation.models.model_registry import build_item_configs

def _cfg(meta):
    item = lambda lbl: {"label": lbl, "fred_id": "X", "weight": 0.05, "group": "g",
        "target_col": "t_yoy", "model": {"type": "univariate",
        "predictors": [{"name": "p_yoy", "lag": 2, "source": "external"}],
        "fallback": "ar1"}}
    return {"meta": meta, "items": {
        "energy": item("E v1"), "energy_v2": item("E v2"),
        "used_vehicles": item("UV v1"), "used_vehicles_v2": item("UV v2"),
    }, "groups": {}}

def test_all_v1_default():
    c = build_item_configs(_cfg({}))
    assert c["energy"].label == "E v1" and c["used_vehicles"].label == "UV v1"
    assert "energy_v2" not in c and "used_vehicles_v2" not in c

def test_used_vehicles_v2_only():
    c = build_item_configs(_cfg({"used_vehicles_model_version": "v2"}))
    assert c["energy"].label == "E v1"
    assert c["used_vehicles"].label == "UV v2"
    assert "used_vehicles_v2" not in c
