from __future__ import annotations

"""
indicator_experiment.py — B3: which indicators close the gap to GDPNow?
=======================================================================
Runs the intra-quarter trajectory under different Kalman indicator sets and reports
ex-COVID MAE-vs-advance (overall + near-release) for each, vs GDPNow on the same grid.

    PYTHONPATH=src python src/backtest/indicator_experiment.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT


def score_traj(traj: pd.DataFrame) -> dict:
    covid = {"2020-Q1", "2020-Q2", "2020-Q3"}
    d = traj[~traj["quarter"].isin(covid)]
    err = (d["nowcast"] - d["actual_advance"]).abs()
    near = d[d["days_to_release"] <= 21]
    near_err = (near["nowcast"] - near["actual_advance"]).abs()
    return {"overall_mae": float(err.mean()), "n": int(len(d)),
            "near_release_mae": float(near_err.mean()), "near_n": int(len(near))}


def main():
    from gdp.backtest.nowcast_trajectory import run_trajectory
    from gdp.models.bridge_model import ComponentConfig
    from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates

    dp = ROOT / "data" / "processed"
    macro = pd.read_csv(dp / "gdp_monthly.csv", index_col="date", parse_dates=True)
    quarterly = pd.read_csv(dp / "gdp_quarterly.csv", index_col="date", parse_dates=True)
    advance = load_advance_gdp()
    release_dates = load_advance_release_dates()
    try:
        daily_hf = pd.read_parquet(dp / "gdp_daily_hf.parquet")
    except Exception:
        daily_hf = pd.DataFrame()

    config = yaml.safe_load(open(ROOT / "src" / "gdp" / "config" / "gdp_components.yaml"))
    component_configs = {k: ComponentConfig.from_yaml(k, c)
                         for k, c in config.get("components", {}).items()}
    groups = config.get("groups", {})
    exclude_quarters = config.get("meta", {}).get("exclude_quarters", [])
    base_kalman = config.get("meta", {}).get("kalman_dfm", {})
    base_inds = list(base_kalman.get("indicators", []))
    quarterly_merged = macro.resample("QS").mean().join(quarterly, how="inner")

    # candidate additions (forward selection), highest a-priori GDP signal first
    candidates = [
        "real_pce_monthly_mom",      # ~68% of GDP — biggest omission
        "mfg_employment",         # manufacturing payroll employment
        "core_capital_goods_orders_mom",   # core capex -> nonres investment
        "auto_sales_mom",            # timely consumption
        "wholesale_inventories_mom", # inventory contribution
        "retail_inventories_mom",
    ]

    def run(inds):
        kcfg = dict(base_kalman); kcfg["indicators"] = inds
        traj = run_trajectory(
            quarterly_merged, macro, daily_hf, component_configs, groups,
            advance, release_dates, oos_start="2019-01-01", n_boot=50,
            exclude_quarters=exclude_quarters, kalman_config=kcfg, ref_step_days=7,
        )
        return score_traj(traj)

    print(f"baseline indicators: {len(base_inds)}  (GDPNow overall 1.23, near 1.13)\n")
    results = []
    base = run(base_inds); base["label"] = "baseline"; results.append(base)
    print(f"{'set':<42}{'overall':>9}{'near≤21d':>10}")
    print(f"{'baseline':<42}{base['overall_mae']:>9.3f}{base['near_release_mae']:>10.3f}")

    # greedy forward selection: keep an addition only if it improves overall MAE
    current = list(base_inds)
    best = base["overall_mae"]
    for c in candidates:
        trial = current + [c]
        r = run(trial); r["label"] = f"+{c}"
        kept = r["overall_mae"] < best - 1e-3
        print(f"{'+'+c:<42}{r['overall_mae']:>9.3f}{r['near_release_mae']:>10.3f}"
              f"   {'KEEP' if kept else 'drop'}")
        if kept:
            current = trial; best = r["overall_mae"]
        results.append(r)

    print(f"\nselected set ({len(current)} indicators): {[c for c in current if c not in base_inds]} added")
    print(f"best overall MAE: {best:.3f}  (baseline {base['overall_mae']:.3f}, GDPNow 1.23)")


if __name__ == "__main__":
    main()
