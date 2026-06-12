#!/usr/bin/env python3
"""
calibration_report.py — GDP Nowcast Calibration Diagnostic
===========================================================
Reproducible diagnostic over the walk-forward results CSV. Locks the
baseline that the Phase 5 calibration work is measured against.

Metrics:
  - coverage(actual, lo, hi)        : empirical CI coverage
  - brier(prob, outcome)            : Brier score for a probability series
  - reliability_gap(prob, actual,T) : mean predicted P(actual>T) - realized freq

Usage:
    PYTHONPATH=src python src/backtest/calibration_report.py
    PYTHONPATH=src python src/backtest/calibration_report.py --csv path/to.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT
DEFAULT_CSV = ROOT / "results" / "backtest" / "gdp_walkforward_results.csv"

# COVID quarters excluded from the "ex-COVID" view (outliers per gdp_components.yaml)
COVID_START = "2020-01-01"
COVID_END = "2020-09-30"

# (threshold value, column name) pairs as written by walk_forward.py
THRESHOLDS = [(0.0, "prob_gt_0.0"), (1.0, "prob_gt_1.0"),
              (2.0, "prob_gt_2.0"), (3.0, "prob_gt_3.0")]


def coverage(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraction of actuals falling within [lo, hi]."""
    actual, lo, hi = np.asarray(actual), np.asarray(lo), np.asarray(hi)
    return float(np.mean((actual >= lo) & (actual <= hi)))


def brier(prob: np.ndarray, outcome: np.ndarray) -> float:
    """Brier score: mean squared error between probability and binary outcome."""
    prob, outcome = np.asarray(prob, float), np.asarray(outcome, float)
    return float(np.mean((prob - outcome) ** 2))


def reliability_gap(prob: np.ndarray, actual: np.ndarray, thresh: float) -> float:
    """Mean predicted P(actual>thresh) minus realized frequency of (actual>thresh).

    Negative => model is under-confident (predicts low); positive => over-confident.
    """
    prob, actual = np.asarray(prob, float), np.asarray(actual, float)
    realized = (actual > thresh).astype(float)
    return float(np.mean(prob) - np.mean(realized))


def _point_metrics(actual: np.ndarray, fc: np.ndarray) -> tuple[float, float, float]:
    actual, fc = np.asarray(actual, float), np.asarray(fc, float)
    ok = ~(np.isnan(actual) | np.isnan(fc))
    actual, fc = actual[ok], fc[ok]
    e = fc - actual
    mae = float(np.abs(e).mean())
    rmse = float(np.sqrt((e ** 2).mean()))
    dir_acc = float(np.mean(np.sign(fc) == np.sign(actual)))
    return mae, rmse, dir_acc


def _ci_cols(df: pd.DataFrame) -> tuple[str, str] | None:
    for lo, hi in [("ci_lower_10", "ci_upper_90"), ("ci_lower_5", "ci_upper_95"),
                   ("ci_lower", "ci_upper")]:
        if lo in df.columns and hi in df.columns:
            return lo, hi
    return None


def report(df: pd.DataFrame) -> None:
    """Print the point, coverage, and threshold-reliability tables (ALL + ex-COVID)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    covid = (df.date >= COVID_START) & (df.date <= COVID_END)

    for label, mask in [("ALL", np.ones(len(df), bool)), ("ex-COVID", ~covid.values)]:
        d = df[mask]
        print(f"\n=== {label}  (n={len(d)}) ===")
        print(f"{'model':<14}{'MAE':>7}{'RMSE':>8}{'dirAcc':>8}")
        for col in ["bridge_fc", "factor_fc", "kalman_fc", "ensemble_fc"]:
            if col in d:
                mae, rmse, da = _point_metrics(d.actual, d[col])
                print(f"{col:<14}{mae:>7.2f}{rmse:>8.2f}{da:>8.0%}")

        ci = _ci_cols(d)
        if ci:
            lo, hi = ci
            cov = coverage(d.actual, d[lo], d[hi])
            width = float((d[hi] - d[lo]).mean())
            print(f"  90% CI coverage: {cov:.0%} (target 90%)  mean width: {width:.2f}pp")

        print(f"  {'thresh':>7}{'meanPred':>10}{'realized':>10}{'gap':>8}{'brier':>8}")
        for T, col in THRESHOLDS:
            if col in d:
                p = d[col].values
                y = (d.actual.values > T).astype(float)
                print(f"  {T:>7.1f}{p.mean():>10.2f}{y.mean():>10.2f}"
                      f"{reliability_gap(p, d.actual.values, T):>8.2f}{brier(p, y):>8.3f}")


def main():
    parser = argparse.ArgumentParser(description="GDP calibration diagnostic report")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    print(f"Calibration report — {args.csv}")
    report(df)


if __name__ == "__main__":
    main()
