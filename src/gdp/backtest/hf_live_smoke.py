"""Isolated HF configuration/serialization smoke; never persists models or signals.

This verifies execution and archive-compatible fitted state, not forecast skill.
Uses explicit cached inputs and refits selected bridge models in memory so missing
current-quarter releases exercise the production legacy fallback path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT, DATA_PROC, BACKTEST_DIR
from shared.signal import _json_safe
from gdp.quarterly_update import load_config, build_component_configs
from gdp.data.transforms import merge_bridge_inputs
from gdp.data.daily_fetcher import compute_daily_transforms
from gdp.models.bridge_model import BridgeModel
from gdp.nowcast.daily_engine import DailyNowcastEngine
from gdp.nowcast.hf_adjust import HFAdjuster


def run(daily_config_path, output, as_of="2026-09-12"):
    paths = {key: DATA_PROC / filename for key, filename in {
        "model": "gdp_models.pkl", "monthly": "gdp_monthly.csv",
        "quarterly": "gdp_quarterly.csv", "daily": "gdp_daily_hf.parquet"}.items()}
    paths["daily_config"] = Path(daily_config_path)
    paths["component_config"] = ROOT / "src/gdp/config/gdp_components.yaml"
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    monthly = pd.read_csv(paths["monthly"], index_col="date", parse_dates=True)
    quarterly = pd.read_csv(paths["quarterly"], index_col="date", parse_dates=True)
    merged = merge_bridge_inputs(monthly, quarterly)
    config = load_config()
    models = {}
    for key, cfg in build_component_configs(config).items():
        model = BridgeModel(cfg, exclude_quarters=config["meta"].get("exclude_quarters", []))
        if not model.fit(merged, str(quarterly.index.max().date())):
            raise RuntimeError(f"Bridge fit failed: {key}")
        models[key] = model
    # Clone fitted bridge state per branch; Kalman and ensemble state likewise
    # start fresh from identical cached bytes for every execution.
    bridge_bytes = pickle.dumps(models)
    bundle_bytes = paths["model"].read_bytes()
    daily_config = yaml.safe_load(paths["daily_config"].read_text())
    daily = compute_daily_transforms(pd.read_parquet(paths["daily"]), daily_config)
    fitted_hf = pickle.loads(bundle_bytes)["hf_adjuster"]
    candidate = HFAdjuster.from_config(daily_config)
    candidate.coefs, candidate.means, candidate.stds = (
        fitted_hf["coefs"], fitted_hf["means"], fitted_hf["stds"])
    old_state = {key: value for key, value in fitted_hf.items() if key != "component_scales"}
    variants = {
        "candidate_direct": candidate,
        "candidate_roundtrip": HFAdjuster.from_dict(candidate.to_dict()),
        "legacy_missing_scales": HFAdjuster.from_dict(old_state),
        "explicit_default_scales": HFAdjuster.from_dict(dict(old_state, component_scales={})),
    }
    results, draws = {}, {}
    for label, adjuster in variants.items():
        bundle = pickle.loads(bundle_bytes)
        engine = DailyNowcastEngine(
            pickle.loads(bridge_bytes), bundle["factor_model"], bundle["ensemble"],
            bundle["aggregator"], daily_config, kalman_model=bundle.get("kalman_model"),
            hf_adjuster=adjuster)
        result = engine.compute_nowcast(merged, monthly, daily, pd.Timestamp(as_of), n_boot=2000, seed=42)
        assert len(result.component_forecasts) == 7
        assert all(np.isfinite(value) for value in result.component_forecasts.values())
        assert np.isfinite([result.ensemble_headline, result.ci_lower, result.ci_upper]).all()
        fallback_keys = {key for key, value in result.release_fallbacks.items() if value}
        assert not fallback_keys.intersection(result.hf_adjustments)
        assert not fallback_keys.intersection(result.hf_diagnostics)
        draws[label] = result.headline_samples
        results[label] = {
            "point": result.ensemble_headline, "ci_lower": result.ci_lower, "ci_upper": result.ci_upper,
            "component_forecasts": result.component_forecasts,
            "release_fallbacks": result.release_fallbacks,
            "hf_adjustments": result.hf_adjustments, "hf_diagnostics": result.hf_diagnostics,
            "degradations": result.degradations,
        }
    for left, right in (("candidate_direct", "candidate_roundtrip"),
                        ("legacy_missing_scales", "explicit_default_scales")):
        np.testing.assert_array_equal(draws[left], draws[right])
        assert results[left] == results[right]
    assert hashes == {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    report = {
        "purpose": "Operational smoke only; not accuracy or uncertainty-calibration evidence.",
        "as_of": as_of, "monthly_last_reference": str(monthly.index.max().date()),
        "training_end": str(quarterly.index.max().date()), "input_sha256": hashes,
        "file_hashes_unchanged": True, "saved_models_or_signals": False,
        "candidate_component_scales": candidate.component_scales,
        "candidate_roundtrip_exact": True, "legacy_default_compatibility_exact": True,
        "hf_coefficients": "Cached fitted coefficients transferred unchanged; selected bridge models fit in memory.",
        "n_boot": 2000, "seed": 42, "results": results,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    print(f"HF operational smoke passed: {output}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-config", type=Path, default=ROOT / "src/gdp/config/daily_sources.yaml")
    parser.add_argument("--output", type=Path, default=BACKTEST_DIR / "gdp_hf/live_smoke.json")
    parser.add_argument("--date", default="2026-09-12")
    args = parser.parse_args()
    run(args.daily_config, args.output, args.date)


if __name__ == "__main__":
    main()
