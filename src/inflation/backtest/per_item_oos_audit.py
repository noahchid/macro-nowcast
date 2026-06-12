"""
per_item_oos_audit.py — Per-Item Out-of-Sample Accuracy Audit
==============================================================
Decision tool: ranks all 17 CPI item-level models by their out-of-sample
accuracy and their weighted contribution to headline forecast error, so the
team can decide which model to rebuild next.

For each item, runs an expanding-window walk-forward over the OOS window.
For each month t: fit a fresh ItemModel with train_end = t - 1 month, then
read model.fitted_values.loc[t] — the genuine one-step-ahead OOS prediction.

Usage:
    python src/backtest/per_item_oos_audit.py [--start 2023-01] [--end 2026-04]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from inflation.data.transforms import compute_all_residuals
from inflation.models.item_model import ItemModel
from inflation.models.model_registry import build_item_configs, load_config


def _to_month_start(s: str) -> pd.Timestamp:
    """Parse a YYYY-MM (or full date) string into a month-start Timestamp."""
    return pd.Timestamp(s).to_period("M").to_timestamp()


def load_macro() -> pd.DataFrame:
    """Load inflation_monthly.csv, attach external data, and derive residual series."""
    data_path = ROOT / "data" / "processed" / "inflation_monthly.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"{data_path} not found. Run monthly_update.py first.")
    macro = pd.read_csv(data_path, index_col="date", parse_dates=True)

    # External data is optional — needed for items like used_vehicles (Manheim).
    try:
        from inflation.data.external_loaders import load_all_external
        macro = load_all_external(macro)
    except Exception:
        pass

    # Derive residual-target columns (other_shelter, other_services, etc.).
    config = load_config()
    macro = compute_all_residuals(macro, config)
    return macro


def audit_item(item_config, macro: pd.DataFrame,
               months: pd.DatetimeIndex) -> dict:
    """
    Run an expanding-window walk-forward for one item over `months`.

    For each month t, fit a fresh ItemModel with train_end = t - 1 month and
    read the OOS prediction from model.fitted_values.loc[t].
    """
    target_col = item_config.target_col
    errors = []
    n_months = 0
    n_fallback = 0

    if target_col not in macro.columns:
        print(f"  WARNING: item '{item_config.key}' ({item_config.label}) — "
              f"target column '{target_col}' not in macro frame; scored 0 months.")
        return {"errors": errors, "n_months": 0, "mae": float("nan")}

    for t in months:
        actual = macro.loc[t, target_col] if t in macro.index else None
        if actual is None or pd.isna(actual):
            continue

        train_end = (t - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
        try:
            model = ItemModel(item_config)
            ok = model.fit(macro, train_end=train_end)
            if not ok:
                continue

            # The configured model's fitted_values are built over its feature
            # frame. If a predictor series is stale/discontinued (e.g.
            # ppi_finished_goods_yoy ends in 2015), the fitted_values never
            # reach the OOS month. In that case force the AR(1) fallback —
            # which is exactly what a live system does with a dead predictor —
            # so the audit stays complete.
            if t not in model.fitted_values.index:
                model = ItemModel(item_config)
                if not model._fit_fallback(macro, train_end=train_end):
                    continue
                if t not in model.fitted_values.index:
                    continue
                n_fallback += 1

            pred = model.fitted_values.loc[t]
            if pd.isna(pred):
                continue
            errors.append(abs(float(actual) - float(pred)))
            n_months += 1
        except Exception as e:
            print(f"  WARN: {item_config.key} failed at {t.date()}: {e}")
            continue

    if n_months == 0:
        print(f"  WARNING: item '{item_config.key}' ({item_config.label}) "
              f"scored 0 months — investigate (no valid fit/prediction produced).")
    elif n_fallback > 0:
        print(f"  NOTE: item '{item_config.key}' ({item_config.label}) used the "
              f"AR(1) fallback for {n_fallback}/{n_months} months "
              f"(configured predictors do not cover the OOS window).")

    mae = sum(errors) / len(errors) if errors else float("nan")
    return {"errors": errors, "n_months": n_months, "mae": mae}


def run_audit(start: str, end: str) -> pd.DataFrame:
    """Run the full per-item OOS audit and return the ranked results table."""
    macro = load_macro()
    config = load_config()
    item_configs = build_item_configs(config)

    # Defensively drop any stray _v2 keys (alternate-model variants).
    item_configs = {k: v for k, v in item_configs.items() if not k.endswith("_v2")}

    months = pd.date_range(_to_month_start(start), _to_month_start(end), freq="MS")
    total_weight = sum(cfg.weight for cfg in item_configs.values())

    print(f"Per-Item OOS Accuracy Audit")
    print(f"  OOS window: {months[0].date()} -> {months[-1].date()} "
          f"({len(months)} months)")
    print(f"  Items: {len(item_configs)}")
    print(f"  Total weight: {total_weight:.4f}")
    print()

    rows = []
    for key, cfg in item_configs.items():
        res = audit_item(cfg, macro, months)
        mae = res["mae"]
        n = res["n_months"]
        weighted = (mae * cfg.weight / total_weight) if (n > 0 and total_weight) else float("nan")
        rows.append({
            "item": cfg.label,
            "key": key,
            "weight": cfg.weight,
            "oos_mae": mae,
            "weighted_contribution": weighted,
            "model_type": cfg.model_type,
            "n_months": n,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("weighted_contribution", ascending=False,
                         na_position="last").reset_index(drop=True)
    return df


def print_table(df: pd.DataFrame) -> None:
    """Print the ranked audit table."""
    hdr = (f"{'Item':<26}{'Weight':>9}{'OOS MAE':>10}"
           f"{'Wt.Contrib':>12}{'Model type':>16}{'N':>5}")
    print(hdr)
    print("-" * len(hdr))
    for _, r in df.iterrows():
        mae = f"{r['oos_mae']:.4f}" if pd.notna(r["oos_mae"]) else "n/a"
        wc = f"{r['weighted_contribution']:.4f}" if pd.notna(r["weighted_contribution"]) else "n/a"
        print(f"{r['item']:<26}{r['weight']:>9.4f}{mae:>10}"
              f"{wc:>12}{r['model_type']:>16}{r['n_months']:>5d}")
    print("-" * len(hdr))
    total_wc = df["weighted_contribution"].sum(skipna=True)
    print(f"{'SUM weighted contribution':<26}{'':>9}{'':>10}{total_wc:>12.4f}")
    print()

    zero = df[df["n_months"] == 0]
    if len(zero) > 0:
        print(f"WARNING: {len(zero)} item(s) scored 0 months: "
              f"{', '.join(zero['key'].tolist())}")
    else:
        print(f"All {len(df)} items scored with non-zero N months.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-item OOS accuracy audit for CPI item models.")
    parser.add_argument("--start", default="2023-01",
                        help="OOS window start (YYYY-MM), default 2023-01")
    parser.add_argument("--end", default="2026-04",
                        help="OOS window end (YYYY-MM), default 2026-04")
    args = parser.parse_args()

    df = run_audit(args.start, args.end)
    print_table(df)

    out_path = ROOT / "results" / "backtest" / "per_item_oos_audit.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
