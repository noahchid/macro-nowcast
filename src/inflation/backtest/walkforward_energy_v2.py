"""
walkforward_energy_v2.py — Side-by-side walk-forward backtest: v1 vs v2.

Reports v1/v2 OOS performance on 2023-04 → 2026-04. April 2026 is the held-out
hardest observation.

Writes:
  - results/backtest/energy_v2_walkforward.csv  (per-month results)
  - results/backtest/energy_v2_summary.txt      (aggregate metrics)
  - results/backtest/energy_v2_coef_ci.csv      (bootstrap CIs on final v2 coefs)
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from inflation.models.model_registry import load_config, build_item_configs
from inflation.models.item_model import ItemModel
from inflation.backtest.energy_v2_data import build_energy_v2_macro

REPORT_START = "2023-04-01"
REPORT_END   = "2026-04-01"
TARGET = "cpi_energy_yoy"


def _build_v(version: str, cfg_full: dict):
    """Build the `energy` ItemConfig for the requested version. Deep-copy to prevent registry pollution."""
    cfg = copy.deepcopy(cfg_full)
    cfg["meta"]["energy_model_version"] = version
    return build_item_configs(cfg)["energy"]


def _refit_and_predict(item_cfg, macro, train_end, target_date):
    """Refit on data up to train_end and produce a 1-step-ahead nowcast for target_date.

    Feature naming mirrors src/models/item_model.py prepare_features:
      - exogenous (name="x"):       column "x_lag{lag}"
      - autoregressive (name="_ar1"): column "{item_cfg.key}_ar1"  (NO _lag suffix)
    """
    m = ItemModel(item_cfg)
    if not m.fit(macro, train_end=train_end.strftime("%Y-%m-%d")):
        return np.nan
    features = {}
    for pred in item_cfg.predictors:
        name = pred["name"]
        lag = pred["lag"]
        if name.startswith("_ar"):
            ar_col = f"{item_cfg.key}_{name[1:]}"  # e.g. "energy_ar1"
            src = target_date - pd.DateOffset(months=lag)
            features[ar_col] = float(macro.loc[src, TARGET]) if src in macro.index and not pd.isna(macro.loc[src, TARGET]) else np.nan
        else:
            col = f"{name}_lag{lag}"
            src = target_date - pd.DateOffset(months=lag)
            features[col] = float(macro.loc[src, name]) if (name in macro.columns and src in macro.index and not pd.isna(macro.loc[src, name])) else np.nan
    return m.predict_value(features)


def bootstrap_coef_ci(X_train, y_train, alpha, n_boot=200, rng=None):
    rng = rng or np.random.default_rng(42)
    coefs_all = []
    n = len(X_train)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = Ridge(alpha=alpha)
        m.fit(X_train.values[idx], y_train.values[idx])
        coefs_all.append(m.coef_)
    coefs_all = np.array(coefs_all)
    rows = []
    for i, col in enumerate(X_train.columns):
        lo, hi = np.percentile(coefs_all[:, i], [5, 95])
        rows.append({
            "predictor": col,
            "mean": float(coefs_all[:, i].mean()),
            "lower_5": float(lo),
            "upper_95": float(hi),
            "ci_crosses_zero": bool(lo < 0 < hi),
        })
    return pd.DataFrame(rows)


def main():
    macro = build_energy_v2_macro()
    cfg_full = load_config()
    v1_cfg = _build_v("v1", cfg_full)
    v2_cfg = _build_v("v2", cfg_full)

    months = pd.date_range(REPORT_START, REPORT_END, freq="MS")
    rows = []
    for m in months:
        train_end = m - pd.DateOffset(months=1)
        actual = float(macro.loc[m, TARGET]) if m in macro.index and not pd.isna(macro.loc[m, TARGET]) else np.nan
        v1 = _refit_and_predict(v1_cfg, macro, train_end, m)
        v2 = _refit_and_predict(v2_cfg, macro, train_end, m)
        rows.append({
            "date": m, "actual": actual, "v1_fc": v1, "v2_fc": v2,
            "v1_err": v1 - actual if not np.isnan(actual) else np.nan,
            "v2_err": v2 - actual if not np.isnan(actual) else np.nan,
        })

    df = pd.DataFrame(rows).set_index("date")
    out_csv = ROOT / "results/backtest/energy_v2_walkforward.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv)

    # Aggregate metrics — guard against any NaN in actual
    valid = df.dropna(subset=["actual", "v1_err", "v2_err"])
    v1_mae = valid["v1_err"].abs().mean()
    v2_mae = valid["v2_err"].abs().mean()
    apr_v1 = df.loc["2026-04-01", "v1_err"] if pd.Timestamp("2026-04-01") in df.index else np.nan
    apr_v2 = df.loc["2026-04-01", "v2_err"] if pd.Timestamp("2026-04-01") in df.index else np.nan
    degraded = ((valid["v2_err"].abs() - valid["v1_err"].abs()) > 1.0).sum()
    degraded_big = ((valid["v2_err"].abs() - valid["v1_err"].abs()) > 2.0).sum()

    crit_A = (v1_mae - v2_mae) / v1_mae >= 0.30
    crit_B = abs(apr_v2) <= 4.0 if not np.isnan(apr_v2) else False
    crit_C = degraded <= 2 and degraded_big == 0

    summary = (
        f"Energy v2 Walk-Forward Backtest Summary\n"
        f"========================================\n"
        f"Reporting window: {REPORT_START} → {REPORT_END}  ({len(valid)} valid months)\n"
        f"v1 OOS MAE:       {v1_mae:.3f}pp\n"
        f"v2 OOS MAE:       {v2_mae:.3f}pp\n"
        f"MAE reduction:    {(v1_mae - v2_mae) / v1_mae * 100:.1f}%   (criterion A: >=30%) -> {'PASS' if crit_A else 'FAIL'}\n"
        f"April 2026 v1:    {apr_v1:+.2f}pp\n"
        f"April 2026 v2:    {apr_v2:+.2f}pp     (criterion B: |err| <= 4pp) -> {'PASS' if crit_B else 'FAIL'}\n"
        f"Months degraded >1pp:  {degraded}    (criterion C: <=2)\n"
        f"Months degraded >2pp:  {degraded_big}    (criterion C: =0)        -> {'PASS' if crit_C else 'FAIL'}\n"
        f"\nOverall: {'SHIP v2' if (crit_A and crit_B and crit_C) else 'DO NOT SHIP -- revisit design (see spec option C)'}\n"
    )
    out_txt = ROOT / "results/backtest/energy_v2_summary.txt"
    out_txt.write_text(summary)
    print(summary)

    # Bootstrap coefficient CIs on v2 trained through April 2026
    try:
        from inflation.backtest.lag_grid_energy_v2 import build_X
        # Use the configured v2 lags
        v2_lags = {p["name"]: p["lag"] for p in v2_cfg.predictors if not p["name"].startswith("_ar")}
        X_full = build_X(macro, v2_lags)
        y_full = macro.loc[X_full.index, TARGET].dropna()
        X_full = X_full.loc[y_full.index]
        # Use the alpha that the final v2 fit selected — refit one to get alpha
        from shared.ridge_fit import fit_ridge_with_cv
        r = fit_ridge_with_cv(X_full, y_full, alpha_grid=v2_cfg.alpha_grid or [0.01, 0.1, 1.0, 10.0])
        ci_df = bootstrap_coef_ci(X_full, y_full, alpha=r.alpha, n_boot=200)
        ci_path = ROOT / "results/backtest/energy_v2_coef_ci.csv"
        ci_df.to_csv(ci_path, index=False)
        print(f"\nFinal alpha: {r.alpha}")
        print(ci_df.to_string(index=False))
        crossing = ci_df[ci_df["ci_crosses_zero"]]
        if len(crossing) > 0:
            print(f"\nWARN: {len(crossing)} predictor(s) have CI crossing zero: {crossing['predictor'].tolist()}")
    except Exception as e:
        print(f"WARN: bootstrap CI step failed: {e}")


if __name__ == "__main__":
    main()
