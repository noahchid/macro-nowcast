"""model_io.py — Model Persistence"""
import pickle
from pathlib import Path

from shared.paths import ROOT
DEFAULT_PATH = ROOT / "data" / "processed" / "fitted_models.pkl"

def save_models(bundle: dict, path: Path = DEFAULT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bundle, f)

def load_models(path: Path = DEFAULT_PATH) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
