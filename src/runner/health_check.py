#!/usr/bin/env python3
"""Fail-fast production artifact validation for CI cold starts/refits."""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

from shared.paths import DATA_PROC, SIGNALS_DIR


def _load(path: Path):
    if not path.exists():
        raise RuntimeError(f"missing required artifact: {path}")
    with path.open("rb") as fh:
        return pickle.load(fh)


def validate_models() -> list[str]:
    errors = []
    try:
        labor = _load(DATA_PROC / "labor_models.pkl")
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
        inflation = _load(DATA_PROC / "inflation_models.pkl")
        models = inflation.get("models", inflation)
        if not models.get("items") or models.get("aggregator") is None:
            errors.append("inflation bundle is incomplete")
    except Exception as exc:
        errors.append(f"inflation bundle: {exc}")

    try:
        gdp = _load(DATA_PROC / "gdp_models.pkl")
        if not gdp.get("bridge_models") or gdp.get("ensemble") is None:
            errors.append("gdp bundle is incomplete")
    except Exception as exc:
        errors.append(f"gdp bundle: {exc}")
    return errors


def validate_signals(require_finite_points: bool = False) -> list[str]:
    errors = []
    for path in SIGNALS_DIR.glob("*.json"):
        try:
            data = json.loads(
                path.read_text(),
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(f"invalid constant {value}")),
            )
            point = data.get("point_estimate")
            if require_finite_points and (
                point is None or not isinstance(point, (int, float))
                or not math.isfinite(point)
            ):
                errors.append(f"{path.name}: non-finite point estimate")
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return errors


def main(check_signals: bool = False, require_finite_points: bool = False) -> int:
    errors = validate_models()
    if check_signals:
        errors += validate_signals(require_finite_points=require_finite_points)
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
    args = parser.parse_args()
    sys.exit(main(args.signals, args.require_finite_points))
