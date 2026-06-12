"""
train_window_sensitivity.py — Test whether extending the training start date
improves energy_v2 OOS performance. Holds lags, alpha grid, and fit method
constant; varies only the earliest date included in training.

Outputs:
  results/backtest/energy_v2_train_window_sensitivity.csv
  results/backtest/energy_v2_train_window_sensitivity.txt
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from shared.ridge_fit import fit_ridge_with_cv  # noqa: E402
from inflation.backtest.energy_v2_data import build_energy_v2_macro  # noqa: E402
from inflation.backtest.lag_grid_energy_v2 import build_X  # noqa: E402

TARGET = "cpi_energy_yoy"
LAGS = {
    "gasoline_retail_yoy": 0,
    "nat_gas_yoy": 2,
    "oil_wti_yoy": 3,
    "electricity_price_yoy": 0,
}
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0]

TRAIN_STARTS = ["1997-01-01", "2000-01-01", "2005-01-01", "2010-01-01"]
COMMON_OOS_START = "2015-04-01"
COMMON_OOS_END = "2026-04-01"

RETRODICT_STARTS = {  # train_start: (oos_start, oos_end)
    "1997-01-01": ("2007-01-01", "2009-12-01"),
    "2000-01-01": ("2007-01-01", "2009-12-01"),
}


def _refit_predict_one(macro: pd.DataFrame, train_start: pd.Timestamp,
                       train_end: pd.Timestamp, target_date: pd.Timestamp) -> float:
    """Train ridge on [train_start, train_end], predict for target_date."""
    X_all = build_X(macro, LAGS)
    y_all = macro.loc[X_all.index, TARGET]
    mask = (X_all.index >= train_start) & (X_all.index <= train_end)
    Xtr = X_all.loc[mask]
    ytr = y_all.loc[mask].dropna()
    Xtr = Xtr.loc[Xtr.index.intersection(ytr.index)]
    ytr = ytr.loc[Xtr.index]
    if len(Xtr) < 24:
        return np.nan
    fit = fit_ridge_with_cv(Xtr, ytr, alpha_grid=ALPHA_GRID)
    if target_date not in X_all.index:
        return np.nan
    x_pred = X_all.loc[target_date].values
    if np.any(np.isnan(x_pred)):
        return np.nan
    return float(x_pred @ fit.coefs.values + fit.intercept)


def run_walkforward(macro: pd.DataFrame, train_start: str,
                    oos_start: str, oos_end: str) -> pd.DataFrame:
    train_start_ts = pd.Timestamp(train_start)
    months = pd.date_range(oos_start, oos_end, freq="MS")
    rows = []
    for t in months:
        train_end = t - pd.DateOffset(months=1)
        if t in macro.index and not pd.isna(macro.loc[t, TARGET]):
            actual = float(macro.loc[t, TARGET])
        else:
            actual = np.nan
        fc = _refit_predict_one(macro, train_start_ts, train_end, t)
        err = fc - actual if not (np.isnan(actual) or np.isnan(fc)) else np.nan
        rows.append({"date": t, "actual": actual, "forecast": fc, "error": err})
    return pd.DataFrame(rows).set_index("date")


def main():
    macro = build_energy_v2_macro()
    print(f"\nMacro available {macro.index.min().date()} -> {macro.index.max().date()}\n")

    all_results = []
    summary_lines = []
    summary_lines.append("Energy v2 - Train-Window Sensitivity")
    summary_lines.append("=" * 72)
    summary_lines.append(f"Common OOS window: {COMMON_OOS_START} -> {COMMON_OOS_END}")
    summary_lines.append("Lags & alpha grid held constant at production v2 spec.")
    summary_lines.append(f"  Lags:  {LAGS}")
    summary_lines.append(f"  Alpha grid: {ALPHA_GRID}")
    summary_lines.append("")

    # --- Common OOS window comparison ---
    header = f"{'Train start':<15} {'N OOS':>7} {'MAE (pp)':>10} {'Max |err|':>10} {'Apr-2026 err':>15}"
    summary_lines.append(header)
    summary_lines.append("-" * len(header))
    for ts in TRAIN_STARTS:
        df = run_walkforward(macro, ts, COMMON_OOS_START, COMMON_OOS_END)
        df["train_start"] = ts
        df["window"] = "common_2015_2026"
        all_results.append(df.reset_index())
        valid = df.dropna(subset=["error"])
        mae = valid["error"].abs().mean()
        max_err = valid["error"].abs().max()
        apr_key = pd.Timestamp("2026-04-01")
        apr_err = df.loc[apr_key, "error"] if apr_key in df.index else np.nan
        n = len(valid)
        apr_str = f"{apr_err:+.3f}" if not pd.isna(apr_err) else "    n/a"
        summary_lines.append(
            f"{ts:<15} {n:>7} {mae:>10.3f} {max_err:>10.3f} {apr_str:>15}"
        )

    # --- 2007-2009 retrodict (where feasible) ---
    summary_lines.append("")
    summary_lines.append("-" * 72)
    summary_lines.append("2007-2009 Retrodict (2008 oil shock - pure structural test)")
    summary_lines.append("-" * 72)
    summary_lines.append(f"{'Train start':<15} {'N OOS':>7} {'MAE (pp)':>10} {'Max |err|':>10}")
    for ts, (rs, re) in RETRODICT_STARTS.items():
        df = run_walkforward(macro, ts, rs, re)
        df["train_start"] = ts
        df["window"] = f"retrodict_{rs[:7]}_{re[:7]}"
        all_results.append(df.reset_index())
        valid = df.dropna(subset=["error"])
        mae = valid["error"].abs().mean() if len(valid) else np.nan
        max_err = valid["error"].abs().max() if len(valid) else np.nan
        n = len(valid)
        mae_str = f"{mae:.3f}" if not pd.isna(mae) else "n/a"
        max_str = f"{max_err:.3f}" if not pd.isna(max_err) else "n/a"
        summary_lines.append(
            f"{ts:<15} {n:>7} {mae_str:>10} {max_str:>10}"
        )

    summary_lines.append("")
    summary_lines.append("=" * 72)
    summary_lines.append("Interpretation:")
    summary_lines.append("  - Common-window MAE: which train start generalizes best to 2015-2026?")
    summary_lines.append("  - 2007-2009 retrodict: does the model predict the 2008 shock")
    summary_lines.append("    spike-then-crash using only pre-shock data? (Strongest structural test.)")
    summary_lines.append("=" * 72)

    summary = "\n".join(summary_lines)
    print(summary)

    out_dir = ROOT / "results/backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(all_results, ignore_index=True).to_csv(
        out_dir / "energy_v2_train_window_sensitivity.csv", index=False
    )
    (out_dir / "energy_v2_train_window_sensitivity.txt").write_text(summary)
    print(f"\nSaved: {out_dir / 'energy_v2_train_window_sensitivity.csv'}")
    print(f"Saved: {out_dir / 'energy_v2_train_window_sensitivity.txt'}")


if __name__ == "__main__":
    main()
