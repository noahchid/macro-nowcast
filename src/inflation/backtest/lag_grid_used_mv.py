"""
Used vehicles v2 lag grid search.

Finds the OOS-optimal lag for the `manheim_yoy` predictor of `cpi_used_mv_yoy`.
Univariate OLS: cpi_used_mv_yoy ~ const + manheim_yoy.shift(lag).

Holds out 2026 entirely. Selects on 2023-01 -> 2025-12 OOS MAE
(expanding-window walk-forward). Always reports the theory-prior lag (2)
alongside the grid winner. OOS MAE, not AIC.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

PREDICTOR = "manheim_yoy"
TARGET = "cpi_used_mv_yoy"
LAG_OPTIONS = [0, 1, 2, 3]
TRAIN_START = "2010-01-01"
TRAIN_END = "2022-12-01"   # first train window ends here; walks forward
SELECT_START = "2023-01-01"
SELECT_END = "2025-12-01"  # 2026 held out
THEORY_LAG = 2
MARGIN = 0.05  # pp; winner must beat theory by more than this


def _fit_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Univariate OLS with intercept. Returns (intercept, slope)."""
    X = np.column_stack([np.ones_like(x), x])
    coefs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coefs[0]), float(coefs[1])


def evaluate(macro: pd.DataFrame, lag: int) -> float:
    """Expanding-window walk-forward OOS MAE over the selection window."""
    feat = macro[PREDICTOR].shift(lag)
    df = pd.DataFrame({"x": feat, "y": macro[TARGET]}).dropna()
    df = df.loc[TRAIN_START:]

    sel_months = df.loc[SELECT_START:SELECT_END].index
    errors = []
    for m in sel_months:
        train_end = m - pd.DateOffset(months=1)
        tr = df.loc[TRAIN_START:train_end]
        if len(tr) < 24:
            continue
        b0, b1 = _fit_ols(tr["x"].values, tr["y"].values)
        pred = b0 + b1 * df.loc[m, "x"]
        errors.append(abs(df.loc[m, "y"] - pred))
    if not errors:
        return float("nan")
    return float(np.mean(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/backtest/used_mv_v2_lag_grid.csv")
    args = parser.parse_args()

    macro = pd.read_csv(
        ROOT / "data/processed/inflation_monthly.csv",
        index_col="date",
        parse_dates=True,
    )

    rows = []
    for lag in LAG_OPTIONS:
        mae = evaluate(macro, lag)
        rows.append({"lag": lag, "oos_mae": mae})
    df = pd.DataFrame(rows)

    by_lag = {int(r.lag): r.oos_mae for r in df.itertuples()}
    theory_mae = by_lag[THEORY_LAG]
    winner_lag = int(df.sort_values("oos_mae").iloc[0]["lag"])
    winner_mae = by_lag[winner_lag]
    margin = theory_mae - winner_mae
    if winner_lag != THEORY_LAG and margin > MARGIN:
        decision = "grid_winner"
        chosen_lag = winner_lag
    else:
        decision = "theory_prior"
        chosen_lag = THEORY_LAG

    print(f"\nSelection window: {SELECT_START} -> {SELECT_END} (2026 held out)")
    print(f"Predictor:        {PREDICTOR}  ->  {TARGET}")
    print("\nPer-lag OOS MAE:")
    for lag in LAG_OPTIONS:
        mark = "  <- theory (lag 2)" if lag == THEORY_LAG else ""
        print(f"  lag {lag}:  {by_lag[lag]:.3f}pp{mark}")
    print(f"\nTheory MAE (lag {THEORY_LAG}): {theory_mae:.3f}pp")
    print(f"Best lag:             {winner_lag} ({winner_mae:.3f}pp)")
    print(f"Margin vs theory:     {margin:+.3f}pp (need >{MARGIN} to pick winner)")
    print(f"Decision:             {decision}")
    print(f"Chosen lag:           {chosen_lag}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
