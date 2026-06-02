from inflation.models.model_registry import build_item_configs

def _cfg(version: str) -> dict:
    return {
        "meta": {"energy_model_version": version, "train_end": "2022-12-01"},
        "items": {
            "energy": {
                "label": "Energy v1", "fred_id": "CPIENGSL", "weight": 0.07,
                "group": "energy", "target_col": "cpi_energy_yoy",
                "model": {"type": "multivariate", "predictors": [
                    {"name": "oil_wti_yoy", "lag": 0, "source": "fred"},
                    {"name": "_ar1", "lag": 1, "source": "self"},
                ], "fallback": "ar1"},
            },
            "energy_v2": {
                "label": "Energy v2", "fred_id": "CPIENGSL", "weight": 0.07,
                "group": "energy", "target_col": "cpi_energy_yoy",
                "model": {"type": "multivariate", "estimator": "ridge",
                          "alpha_grid": [0.1, 1.0], "predictors": [
                    {"name": "gasoline_retail_yoy", "lag": 0, "source": "daily"},
                    {"name": "_ar1", "lag": 1, "source": "self"},
                ], "fallback": "ar1"},
            },
        },
        "groups": {"energy": ["energy"]},
    }

def test_v1_picks_legacy_energy():
    configs = build_item_configs(_cfg("v1"))
    assert configs["energy"].label == "Energy v1"
    assert "energy_v2" not in configs

def test_v2_substitutes_energy_v2_under_energy_key():
    configs = build_item_configs(_cfg("v2"))
    assert configs["energy"].label == "Energy v2"
    assert configs["energy"].estimator == "ridge"
    assert "energy_v2" not in configs
