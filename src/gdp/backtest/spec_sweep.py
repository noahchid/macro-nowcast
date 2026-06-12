from __future__ import annotations

"""
spec_sweep.py — Overfitting / spec-stability stress test (#4)
=============================================================
Re-runs the intra-quarter trajectory across hyperparameter settings and reports
ex-COVID MAE-vs-advance for each. Flat-ish MAE across reasonable settings => robust;
big swings => knife-edge / overfit.

    PYTHONPATH=src python src/backtest/spec_sweep.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT


def main():
    from gdp.backtest.nowcast_trajectory import run_trajectory
    from gdp.models.bridge_model import ComponentConfig
    from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates

    dp = ROOT / "data" / "processed"
    macro = pd.read_csv(dp / "gdp_monthly.csv", index_col="date", parse_dates=True)
    quarterly = pd.read_csv(dp / "gdp_quarterly.csv", index_col="date", parse_dates=True)
    advance = load_advance_gdp(); release_dates = load_advance_release_dates()
    try:
        daily_hf = pd.read_parquet(dp / "gdp_daily_hf.parquet")
    except Exception:
        daily_hf = pd.DataFrame()
    config = yaml.safe_load(open(ROOT / "src" / "gdp" / "config" / "gdp_components.yaml"))
    ccfg = {k: ComponentConfig.from_yaml(k, c) for k, c in config["components"].items()}
    groups = config.get("groups", {})
    exq = config["meta"].get("exclude_quarters", [])
    base_k = config["meta"].get("kalman_dfm", {})
    qm = macro.resample("QS").mean().join(quarterly, how="inner")
    covid = {"2020-Q1", "2020-Q2", "2020-Q3"}

    def run(n_factors, power, window):
        kcfg = dict(base_k); kcfg["n_factors"] = n_factors
        traj = run_trajectory(qm, macro, daily_hf, ccfg, groups, advance, release_dates,
                              oos_start="2016-01-01", n_boot=50, exclude_quarters=exq,
                              kalman_config=kcfg, ref_step_days=7,
                              ens_power=power, ens_window=window)
        d = traj[~traj.quarter.isin(covid)]
        return float((d.nowcast - d.actual_advance).abs().mean()), len(d)

    # default config
    base = run(2, 3, 12)
    print(f"DEFAULT  n_factors=2 power=3 window=12 -> MAE={base[0]:.3f} (n={base[1]})\n")
    print(f"{'knob':<26}{'MAE':>8}{'vs default':>12}")
    grid = [
        ("n_factors=3", dict(n_factors=3, power=3, window=12)),
        ("n_factors=4", dict(n_factors=4, power=3, window=12)),
        ("power=1", dict(n_factors=2, power=1, window=12)),
        ("power=2", dict(n_factors=2, power=2, window=12)),
        ("window=8", dict(n_factors=2, power=3, window=8)),
        ("window=16", dict(n_factors=2, power=3, window=16)),
        ("window=24", dict(n_factors=2, power=3, window=24)),
    ]
    maes = [base[0]]
    for label, kw in grid:
        mae, n = run(**kw)
        maes.append(mae)
        print(f"{label:<26}{mae:>8.3f}{mae-base[0]:>+12.3f}")
    print(f"\nspread across {len(maes)} specs: min={min(maes):.3f} max={max(maes):.3f} "
          f"range={max(maes)-min(maes):.3f}  (small range => robust, not knife-edge)")


if __name__ == "__main__":
    main()
