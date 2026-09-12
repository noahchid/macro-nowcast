#!/usr/bin/env python3
"""Fail-fast production artifact validation for CI cold starts/refits."""
from __future__ import annotations

import json
import math
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from shared.paths import DATA_PROC, SIGNALS_DIR


def _load(path: Path):
    if not path.exists():
        raise RuntimeError(f"missing required artifact: {path}")
    with path.open("rb") as fh:
        return pickle.load(fh)


def validate_models(data_proc: Path | None = None) -> list[str]:
    data_proc = Path(data_proc) if data_proc is not None else DATA_PROC
    errors = []
    try:
        labor = _load(data_proc / "labor_models.pkl")
        # Claims is intentionally excluded from the hard gate: it depends on an
        # external weekly feed and is self-healed in the daily nowcast, then
        # verified by the post-email finite-signal check. Gating on it here
        # would let a transient claims issue suppress the entire email.
        for key in ("unemployment_model", "nfp_model"):
            model = labor.get(key)
            if key == "nfp_model":
                children = (
                    getattr(model, "ols_model", None),
                    getattr(model, "ridge_model", None),
                )
                if model is None or not any(
                    getattr(child, "model", None) is not None
                    for child in children if child is not None
                ):
                    errors.append("labor nfp_model is unfitted")
            elif model is None or getattr(model, "model", None) is None:
                errors.append(f"labor {key} is unfitted")
    except Exception as exc:
        errors.append(f"labor bundle: {exc}")

    try:
        inflation = _load(data_proc / "inflation_models.pkl")
        models = inflation.get("models", inflation)
        if not models.get("items") or models.get("aggregator") is None:
            errors.append("inflation bundle is incomplete")
    except Exception as exc:
        errors.append(f"inflation bundle: {exc}")

    try:
        gdp = _load(data_proc / "gdp_models.pkl")
        expected = {"pce_goods", "pce_services", "nonres_fixed_investment",
                    "residential_investment", "inventories", "government", "net_exports"}
        bridges = gdp.get("bridge_models") or {}
        for key in sorted(expected):
            if getattr(bridges.get(key), "model", None) is None:
                errors.append(f"gdp bridge {key} is missing or unfitted")
        if gdp.get("factor_model") is not None and getattr(gdp["factor_model"], "second_stage", None) is None:
            errors.append("gdp factor_model is unfitted")
        for key in ("factor_model", "ensemble", "aggregator"):
            if gdp.get(key) is None:
                errors.append(f"gdp {key} is missing")
    except Exception as exc:
        errors.append(f"gdp bundle: {exc}")
    return errors


REQUIRED_SIGNALS = {"inflation_headline", "inflation_core", "labor", "labor_claims",
                    "labor_unemployment", "labor_payrolls", "gdp"}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_signals(require_finite_points: bool = False, run_date=None,
                     signals_dir: Path | None = None) -> list[str]:
    errors = []
    folder = Path(signals_dir) if signals_dir is not None else SIGNALS_DIR
    expected_date = (str(run_date) if run_date is not None else
                     datetime.now(ZoneInfo("America/New_York")).date().isoformat())
    for system in sorted(REQUIRED_SIGNALS):
        path = folder / f"{system}.json"
        if not path.is_file():
            errors.append(f"{path.name}: missing required signal")
            continue
        try:
            data = json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid constant {value}")))
            if not isinstance(data, dict):
                raise ValueError("signal must be an object")
            if data.get("system") != system:
                errors.append(f"{path.name}: signal system does not match filename")
            if data.get("date") != expected_date:
                errors.append(f"{path.name}: expected run date {expected_date}, found {data.get('date')}")
            if not isinstance(data.get("target_period"), str) or not data["target_period"]:
                errors.append(f"{path.name}: missing target period")
            point = data.get("point_estimate")
            if (point is not None or require_finite_points) and not _finite(point):
                errors.append(f"{path.name}: non-finite point estimate")
            low, high = data.get("ci_lower"), data.get("ci_upper")
            if low is not None or high is not None or require_finite_points:
                if not (_finite(low) and _finite(high)):
                    errors.append(f"{path.name}: interval bounds must both be finite")
                elif low > high:
                    errors.append(f"{path.name}: interval bounds are reversed")
            probabilities = data.get("probabilities", {})
            if not isinstance(probabilities, dict):
                errors.append(f"{path.name}: probabilities must be an object")
            else:
                for key, value in probabilities.items():
                    # Existing labor regime contract stores these signed macro
                    # diagnostics here; they are not probability estimates.
                    if system == "labor" and key in {"sahm_indicator", "sahm_distance"}:
                        continue
                    if not _finite(value) or not 0 <= value <= 1:
                        errors.append(f"{path.name}: probability {key} must be finite and within [0,1]")
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return errors


def main(check_signals: bool = False, require_finite_points: bool = False, run_date=None) -> int:
    errors = validate_models()
    if check_signals:
        errors += validate_signals(require_finite_points=require_finite_points, run_date=run_date)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("Production artifact health check passed.")
    return 0


if __name__ == "__main__":
    import argparse
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", action="store_true")
    parser.add_argument("--require-finite-points", action="store_true")
    parser.add_argument("--date", help="Expected signal run date (default: today in New York)")
    args = parser.parse_args()
    sys.exit(main(args.signals, args.require_finite_points, args.date))
