"""
Energy v2 lag grid search.

Holds out 2026 entirely. Selects on 2023-01 → 2025-12 OOS MAE.
Always reports theory-prior lags alongside grid winner.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from shared.ridge_fit import fit_ridge_with_cv  # noqa: E402
from inflation.backtest.energy_v2_data import build_energy_v2_macro  # noqa: E402

PREDICTORS = ["gasoline_retail_yoy", "nat_gas_yoy", "oil_wti_yoy", "electricity_price_yoy"]
LAG_OPTIONS = [0, 1, 2, 3]
TRAIN_END = "2022-12-01"
SELECT_END = "2025-12-01"
TARGET = "cpi_energy_yoy"

THEORY_LAGS = {
    "gasoline_retail_yoy": 0,
    "nat_gas_yoy": 1,
    "oil_wti_yoy": 1,
    "electricity_price_yoy": 2,
}


def build_X(macro: pd.DataFrame, lags: dict) -> pd.DataFrame:
    # Column naming MUST match ItemModel.prepare_features:
    #   exogenous: "{name}_lag{lag}"
    #   autoregressive: "{key}_ar1" (NO _lag suffix)
    cols = {}
    for p, l in lags.items():
        cols[f"{p}_lag{l}"] = macro[p].shift(l)
    cols["energy_ar1"] = macro[TARGET].shift(1)
    return pd.DataFrame(cols).dropna()


def evaluate(macro: pd.DataFrame, lags: dict) -> dict:
    X = build_X(macro, lags)
    y = macro.loc[X.index, TARGET]
    # Drop rows where target is NaN (e.g., 2025-10 due to delayed release)
    mask = y.notna()
    X, y = X.loc[mask], y.loc[mask]
    Xtr, ytr = X.loc[:TRAIN_END], y.loc[:TRAIN_END]
    sel_start = pd.Timestamp(TRAIN_END) + pd.DateOffset(months=1)
    Xte = X.loc[sel_start:SELECT_END]
    yte = y.loc[Xte.index]
    if len(Xtr) < 24 or len(Xte) < 6:
        return None
    fit = fit_ridge_with_cv(Xtr, ytr, alpha_grid=[0.01, 0.1, 1.0, 10.0])
    pred = (Xte.values @ fit.coefs.values) + fit.intercept
    return {
        "mae": float(np.mean(np.abs(yte.values - pred))),
        "alpha": fit.alpha,
        **{f"lag_{p}": l for p, l in lags.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/backtest/energy_v2_lag_grid.csv")
    args = parser.parse_args()

    macro = build_energy_v2_macro()
    rows = []
    for combo in itertools.product(LAG_OPTIONS, repeat=len(PREDICTORS)):
        lags = dict(zip(PREDICTORS, combo))
        r = evaluate(macro, lags)
        if r:
            rows.append(r)
    df = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)

    # Locate theory row
    theory_mask = pd.Series(True, index=df.index)
    for p, l in THEORY_LAGS.items():
        theory_mask &= (df[f"lag_{p}"] == l)
    theory_row = df[theory_mask].iloc[0]
    winner_row = df.iloc[0]
    margin = theory_row["mae"] - winner_row["mae"]
    decision = "grid_winner" if margin > 0.05 else "theory_prior"

    print(f"\nGrid size:     {len(df)} combos")
    print(f"Theory MAE:    {theory_row['mae']:.3f}pp  (lags={THEORY_LAGS})")
    print(f"Winner MAE:    {winner_row['mae']:.3f}pp  (alpha={winner_row['alpha']})")
    print(f"Margin:        {margin:+.3f}pp (need >0.05 to pick winner)")
    print(f"Decision:      {decision}")
    if decision == "theory_prior":
        print(f"Final lags:    {THEORY_LAGS}")
    else:
        print("Final lags:    " + str({p: int(winner_row[f'lag_{p}']) for p in PREDICTORS}))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
