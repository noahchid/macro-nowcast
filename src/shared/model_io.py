"""model_io.py — Model Persistence"""
import pickle
import os
import tempfile
from pathlib import Path

from shared.paths import ROOT
DEFAULT_PATH = ROOT / "data" / "processed" / "fitted_models.pkl"

def save_models(bundle: dict, path: Path = DEFAULT_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(bundle, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)

def load_models(path: Path = DEFAULT_PATH) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
