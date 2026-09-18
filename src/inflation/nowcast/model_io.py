"""
model_io.py — Serialize/Deserialize Fitted Models
===================================================
Saves and loads the fitted model dict (items, aggregator, config, train_end)
so the daily nowcast can run without refitting.
"""

import pickle
from pathlib import Path

MODEL_VERSION = 1


def save_fitted_models(models: dict, path: Path):
    """
    Save fitted models dict to pickle.
    Called at end of monthly_update.py.
    """
    payload = {
        "version": MODEL_VERSION,
        "models": models,
    }
    from shared.model_io import save_models
    save_models(payload, path)


def load_fitted_models(path: Path) -> dict:
    """
    Load fitted models from pickle.
    Returns the models dict (same structure as fit_all_models() output).
    Raises RuntimeError if version mismatch.
    """
    with open(path, "rb") as f:
        payload = pickle.load(f)

    if isinstance(payload, dict) and "version" in payload:
        if payload["version"] != MODEL_VERSION:
            raise RuntimeError(
                f"Model pickle version mismatch: file has v{payload['version']}, "
                f"expected v{MODEL_VERSION}. Re-run monthly_update.py to regenerate."
            )
        models = payload["models"]
    else:
        models = payload
    from inflation.nowcast.calibration_store import compatible_calibrators
    models["calibrators"] = compatible_calibrators(models.get("calibrators"))
    return models
