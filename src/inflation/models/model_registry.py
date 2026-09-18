"""
model_registry.py — Config-Driven Model Registry
==================================================
Reads cpi_items.yaml, creates ItemModel instances, and fits them all.
"""

from pathlib import Path

import pandas as pd
import yaml

from inflation.models.item_model import ItemConfig, ItemModel

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "cpi_items.yaml"


def load_config(path: str = None) -> dict:
    """Load and return the full YAML config."""
    p = Path(path) if path else CONFIG_PATH
    with open(p) as f:
        return yaml.safe_load(f)


def build_item_configs(config: dict) -> dict[str, ItemConfig]:
    """Parse YAML items into ItemConfig dataclasses.

    For any item key ending in '_v2': base = key without '_v2';
    meta['{base}_model_version'] (default 'v1') decides — 'v2' substitutes
    the _v2 spec under base, else the _v2 spec is dropped.
    """
    meta = config.get("meta", {})
    items_raw = dict(config.get("items", {}))
    for v2_key in [k for k in list(items_raw) if k.endswith("_v2")]:
        base = v2_key[:-3]
        if meta.get(f"{base}_model_version", "v1") == "v2":
            items_raw[base] = items_raw.pop(v2_key)
        else:
            items_raw.pop(v2_key, None)
    return {key: ItemConfig.from_yaml(key, spec) for key, spec in items_raw.items()}


def build_models(config: dict) -> dict[str, ItemModel]:
    """Create ItemModel instances from config."""
    configs = build_item_configs(config)
    return {key: ItemModel(cfg) for key, cfg in configs.items()}


def fit_all(models: dict[str, ItemModel], macro: pd.DataFrame,
            train_end: str, train_start: str = None) -> dict[str, ItemModel]:
    """
    Fit all models on training data.
    Returns the same dict with fitted models (models are mutated in-place).
    """
    for key, model in models.items():
        success = model.fit(macro, train_end, train_start=train_start)
        if not success:
            print(f"  WARN: {key} ({model.config.label}) failed to fit — "
                  f"will use last observed value as forecast")
    return models


def get_train_end(config: dict) -> str:
    """Get training cutoff from config meta."""
    return config.get("meta", {}).get("train_end", "2022-12-01")
