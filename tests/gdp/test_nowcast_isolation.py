"""The nowcast branch must not touch the forecast path."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).parent / "fixtures"
MANIFEST = json.loads((FIX / "forecast_path_hashes.json").read_text())
FORECAST_MODULES = [k for k in MANIFEST if not k.startswith("__") and k.endswith(".py")]


def test_forecast_path_files_unchanged():
    for rel, digest in MANIFEST.items():
        if rel.startswith("__"):
            continue
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel


def test_fred_series_set_unchanged():
    from gdp.data.fred_fetcher import _collect_fred_series, _load_config

    assert sorted(_collect_fred_series(_load_config())) == MANIFEST["__fred_series__"]


def test_forecast_modules_never_import_nowcast_hf():
    assert FORECAST_MODULES
    for rel in FORECAST_MODULES:
        assert "nowcast_hf" not in (ROOT / rel).read_text(), rel
