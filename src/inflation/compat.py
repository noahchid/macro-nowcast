"""
compat.py — Backward Compatibility Layer
==========================================
Re-exports the old interface (W, W_TOTAL, LAG, TRAIN_END, etc.) so that
release_signal.py works unchanged during the transition to item-level models.

The old 5-component weights and lags are reconstructed from the config.
"""

from inflation.models.model_registry import load_config

_config = load_config()
_items = _config.get("items", {})

# Reconstruct old 5-group weight dict by summing item weights per group
_group_weights = {}
for _item in _items.values():
    _g = _item.get("group", "unknown")
    _group_weights[_g] = _group_weights.get(_g, 0) + _item.get("weight", 0)

# Map new group names to old component names
_GROUP_MAP = {
    "shelter": "shelter",
    "supercore_services": "supercore",
    "core_goods": "supercore",      # old system lumped goods into supercore
    "food": None,                    # split below
    "energy": "energy",
}

# Old-style W dict: shelter, supercore (services+goods), food_home, food_away, energy
W = {
    "shelter": _group_weights.get("shelter", 0.362),
    "supercore": (
        _group_weights.get("supercore_services", 0.260) +
        _group_weights.get("core_goods", 0.175)
    ),
    "food_home": _items.get("food_home", {}).get("weight", 0.085),
    "food_away": _items.get("food_away", {}).get("weight", 0.055),
    "energy": _group_weights.get("energy", 0.070),
}
W_TOTAL = sum(W.values())

TRAIN_END = _config.get("meta", {}).get("train_end", "2022-12-01")

# Old-style lag dict (representative lags for each group)
LAG = {
    "shelter": 13,
    "supercore": 13,
    "energy": 1,
    "food_home": 7,
    "food_away": 6,
}
