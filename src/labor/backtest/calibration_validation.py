"""
calibration_validation.py — Phase 1 Validation Gate (NFP)
==========================================================
Before/after comparison of interval coverage, width, and threshold-probability
Brier scores over the most recent 24 months of the NFP walk-forward
(expanding; nothing used at t is fit on t or later):

  before      — in-sample-residual bootstrap (residual_scale = 1.0, the prior
                default), columns already in walkforward_nfp.csv
  bandaid_2x  — in-sample-residual bootstrap with the ad-hoc residual_scale=2.0
                multiplier (re-run in memory; never written to the csv)
  calibrated  — signed split-conformal intervals + t-blend threshold
                probabilities from out-of-sample errors (cal_* columns,
                computed expanding inside the walk-forward)

Gate (per the common spec):
  * calibrated 90% CI empirical coverage in [80%, 98%]
  * calibrated 80% CI empirical coverage in [68%, 92%]
  * calibrated Brier at each threshold <= the in-sample-residual baseline
  * Brier vs climatology reported for honesty (not gated)

Outputs: results/backtest/labor_calibration_validation.csv and .md
Exit code 1 if the gate fails.

Usage:
    PYTHONPATH=src python3 src/backtest/calibration_validation.py
    PYTHONPATH=src python3 src/backtest/calibration_validation.py --eval-months 24
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from labor.backtest.walk_forward import (
    backtest_nfp, COVID_START, COVID_END, NFP_THRESHOLDS,
)
from shared.calibration import (
    empirical_coverage, mean_interval_width, brier_score,
)

from shared.paths import ROOT
BACKTEST_DIR = ROOT / "results" / "backtest"

GATE_90 = (0.80, 0.98)
GATE_80 = (0.68, 0.92)


def _ex_covid(df: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(df["date"])
    mask = (dates >= pd.Timestamp(COVID_START)) & (dates <= pd.Timestamp(COVID_END))
    return df[~mask]


def _method_metrics(df: pd.DataFrame, ci_cols: dict, prob_prefix: str) -> dict:
    """Coverage / width / per-threshold Brier for one method on the eval frame."""
    out = {
        "coverage_90": empirical_coverage(df["actual"], df[ci_cols["lo90"]], df[ci_cols["hi90"]]),
        "coverage_80": empirical_coverage(df["actual"], df[ci_cols["lo80"]], df[ci_cols["hi80"]]),
        "width_90": mean_interval_width(df[ci_cols["lo90"]], df[ci_cols["hi90"]]),
        "width_80": mean_interval_width(df[ci_cols["lo80"]], df[ci_cols["hi80"]]),
    }
    for t in NFP_THRESHOLDS:
        outcomes = (df["actual"] > t).astype(float)
        out[f"brier_gt_{t}"] = brier_score(df[f"{prob_prefix}{t}"], outcomes)
    return out


def _climatology_brier(full: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    """Expanding climatology: P(NFP > t) at date i = ex-COVID base rate over
    all walk-forward rows strictly before i."""
    full = full.reset_index(drop=True)
    dates = pd.to_datetime(full["date"])
    covid = (dates >= pd.Timestamp(COVID_START)) & (dates <= pd.Timestamp(COVID_END))
    out = {}
    eval_dates = set(pd.to_datetime(eval_df["date"]))
    for t in NFP_THRESHOLDS:
        hits = (full["actual"] > t).astype(float)
        probs, outcomes = [], []
        for i in range(len(full)):
            if dates[i] not in eval_dates:
                continue
            past = hits[(~covid) & (dates < dates[i])]
            if len(past) == 0:
                continue
            probs.append(float(past.mean()))
            outcomes.append(hits[i])
        out[f"brier_gt_{t}"] = brier_score(np.array(probs), np.array(outcomes))
    return out


def _to_markdown(df: pd.DataFrame) -> str:
    """Minimal markdown table (avoids the optional tabulate dependency)."""
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_validation(eval_months: int = 24, n_boot: int = 1000) -> tuple[pd.DataFrame, bool, str]:
    wf_path = BACKTEST_DIR / "walkforward_nfp.csv"
    wf = pd.read_csv(wf_path, parse_dates=["date"])

    # Re-run the bootstrap at the ad-hoc residual_scale=2.0 (band-aid), in memory.
    print("Re-running NFP walk-forward at residual_scale=2.0 (band-aid comparison)...")
    monthly = pd.read_csv(ROOT / "data" / "processed" / "labor_monthly.csv",
                          index_col="date", parse_dates=True)
    from labor.data.transforms import compute_all_transforms
    monthly = compute_all_transforms(monthly)
    from labor.models.model_registry import load_config, build_target_configs
    nfp_cfg = build_target_configs(load_config())["nfp"]
    wf2 = backtest_nfp(monthly, nfp_cfg, oos_start="2019-01-01", n_boot=n_boot,
                       residual_scale=2.0)
    wf2 = wf2.rename(columns={c: f"s2_{c}" for c in wf2.columns if c != "date"})
    merged = wf.merge(wf2, on="date", how="left")

    # Evaluation window: most recent `eval_months` ex-COVID rows with
    # calibrated values (expanding -> earliest rows are warm-up NaN).
    usable = _ex_covid(merged).dropna(subset=["cal_ci_lower", "cal_prob_gt_0"])
    eval_df = usable.tail(eval_months)
    print(f"Evaluation window: {str(eval_df['date'].iloc[0])[:10]} .. "
          f"{str(eval_df['date'].iloc[-1])[:10]}  (n={len(eval_df)})")

    methods = {
        "before_insample_bootstrap": _method_metrics(
            eval_df, {"lo90": "ci_lower", "hi90": "ci_upper",
                      "lo80": "ci80_lower", "hi80": "ci80_upper"}, "prob_gt_"),
        "bandaid_scale2_bootstrap": _method_metrics(
            eval_df, {"lo90": "s2_ci_lower", "hi90": "s2_ci_upper",
                      "lo80": "s2_ci80_lower", "hi80": "s2_ci80_upper"}, "s2_prob_gt_"),
        "calibrated_oos": _method_metrics(
            eval_df, {"lo90": "cal_ci_lower", "hi90": "cal_ci_upper",
                      "lo80": "cal_ci80_lower", "hi80": "cal_ci80_upper"}, "cal_prob_gt_"),
    }
    clim = _climatology_brier(merged, eval_df)

    table = pd.DataFrame(methods)
    table["climatology"] = pd.Series(clim)
    table.index.name = "metric"

    # --- Gate ---
    cal = methods["calibrated_oos"]
    base = methods["before_insample_bootstrap"]
    checks = []
    checks.append(("90% coverage in [80,98]",
                   GATE_90[0] <= cal["coverage_90"] <= GATE_90[1],
                   f"{cal['coverage_90']:.1%}"))
    checks.append(("80% coverage in [68,92]",
                   GATE_80[0] <= cal["coverage_80"] <= GATE_80[1],
                   f"{cal['coverage_80']:.1%}"))
    for t in NFP_THRESHOLDS:
        k = f"brier_gt_{t}"
        checks.append((f"Brier gt_{t} <= in-sample baseline",
                       cal[k] <= base[k] + 1e-12,
                       f"{cal[k]:.4f} vs {base[k]:.4f}"))
    passed = all(ok for _, ok, _ in checks)

    # --- Write outputs ---
    csv_path = BACKTEST_DIR / "labor_calibration_validation.csv"
    table.round(4).to_csv(csv_path)

    md = ["# Phase 1 Calibration Validation — NFP",
          "",
          f"Evaluation: most recent {len(eval_df)} ex-COVID months "
          f"({str(eval_df['date'].iloc[0])[:10]} .. {str(eval_df['date'].iloc[-1])[:10]}), "
          "expanding — every calibrated value at t was computed from out-of-sample "
          "walk-forward errors strictly before t.",
          "",
          "Methods: `before_insample_bootstrap` = prior default (in-sample residual "
          "bootstrap, scale 1.0); `bandaid_scale2_bootstrap` = the ad-hoc "
          "residual_scale=2.0 multiplier; `calibrated_oos` = signed split-conformal "
          "intervals + t-blend threshold probabilities from out-of-sample errors "
          "(vol-conditioned; intervals require >= 30 OOS errors, probabilities "
          ">= 20 — guarded by the 1/(2n) tail floor; the expanding isotonic "
          "layer activates at >= 60 (prob, outcome) history pairs). "
          "Climatology Brier reported for honesty (not gated).",
          "",
          _to_markdown(table.round(4)),
          "",
          "## Gate",
          ""]
    for name, ok, detail in checks:
        md.append(f"- {'PASS' if ok else 'FAIL'} — {name}: {detail}")
    md.append("")
    md.append(f"**Overall: {'PASS' if passed else 'FAIL'}**")
    md_path = BACKTEST_DIR / "labor_calibration_validation.md"
    md_path.write_text("\n".join(md))

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {md_path}")
    print("\n" + table.round(4).to_string())
    print("\nGate:")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'} — {name}: {detail}")
    print(f"\nOverall: {'PASS' if passed else 'FAIL'}")
    return table, passed, str(md_path)


def main():
    parser = argparse.ArgumentParser(description="Phase 1 calibration validation gate")
    parser.add_argument("--eval-months", type=int, default=24)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    _, passed, _ = run_validation(eval_months=args.eval_months, n_boot=args.n_boot)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
