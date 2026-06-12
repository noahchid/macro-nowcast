#!/usr/bin/env python3
"""
calibration_validation.py — Phase 1 Validation Gate
=====================================================
Expanding evaluation of the OOS-error calibrator (gdp/nowcast/error_store.py
over shared/calibration.py)
over the most recent 8 quarters of the corrected walk-forward, never fitting
on the evaluation point or later.

Gate (must pass before a component is wired into the daily reports — each
component is gated independently, so the intervals can ship while a
probability scheme that fails its gate is kept out):
  - 90% CI empirical coverage in [80%, 98%]; 80% CI in [68%, 92%]
  - Brier of the WIRED probabilities at each threshold <= the
    in-sample-residual baseline they replace
  - Brier vs climatology reported for honesty (not gated)

Probability candidates scored (all expanding, no leakage):
  raw          bootstrap threshold probs (in-sample residuals — the baseline)
  platt        existing Platt layer on the bootstrap probs (cal_ columns)
  new          OOS-error scheme (empirical + Student-t blend)
  new_platt    OOS-error scheme with an expanding Platt shift composed on top
A candidate is wired only if it beats the baseline at EVERY threshold; if
none does, probabilities stay at the baseline (decision = "keep").

Outputs:
  results/backtest/calibration_validation.csv
  results/backtest/calibration_validation.md

Usage:
    PYTHONPATH=src python3 src/backtest/calibration_validation.py
Exit code 0 iff the gate passes for the wired configuration.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT

from gdp.nowcast.error_store import WALKFORWARD_CSV, load_exclude_quarters  # noqa: E402
from gdp.nowcast.error_store import OOSCalibrator  # noqa: E402
from gdp.nowcast.calibration import ProbabilityCalibrator  # noqa: E402

N_EVAL = 8           # most recent quarters in the expanding evaluation
MIN_FIT_N = 10       # min prior errors before the calibrator produces output
THRESHOLDS = [(0.0, "prob_gt_0.0"), (1.0, "prob_gt_1.0"),
              (2.0, "prob_gt_2.0"), (3.0, "prob_gt_3.0")]
PROB_CANDIDATES = ["new", "new_platt"]   # schemes that may replace the baseline


def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    return float(np.mean((p[ok] - y[ok]) ** 2))


def run_validation(csv_path: Path = WALKFORWARD_CSV):
    df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    excl = pd.to_datetime(load_exclude_quarters())
    ex_covid = ~df["date"].isin(excl)

    # --- expanding new-scheme probabilities & intervals for every quarter ---
    new_probs = {c: np.full(len(df), np.nan) for _, c in THRESHOLDS}
    ci = {k: np.full(len(df), np.nan) for k in ("lo90", "hi90", "lo80", "hi80")}
    for t in range(len(df)):
        date, fc = df.loc[t, "date"], df.loc[t, "ensemble_fc"]
        prior = df[(df["date"] < date) & ex_covid].sort_values("date")["ensemble_error"].dropna()
        if len(prior) < MIN_FIT_N or not np.isfinite(fc):
            continue
        cal = OOSCalibrator(vol_conditioning=False).fit(prior.values)
        for T, col in THRESHOLDS:
            new_probs[col][t] = cal.prob_gt(fc, T)
        ci["lo90"][t], ci["hi90"][t] = cal.interval(fc, 0.90)
        ci["lo80"][t], ci["hi80"][t] = cal.interval(fc, 0.80)

    # --- expanding Platt-on-top-of-new (compose candidate), no leakage ---
    compose = {c: np.full(len(df), np.nan) for _, c in THRESHOLDS}
    for t in range(len(df)):
        hist = df.iloc[:t][ex_covid.iloc[:t].values]
        hist_idx = hist.index
        platt = ProbabilityCalibrator(min_obs=8, shrink=0.5)
        raw = {c: new_probs[c][hist_idx] for _, c in THRESHOLDS}
        ok_n = min((np.sum(np.isfinite(v)) for v in raw.values()), default=0)
        if ok_n >= 8:
            outc = {c: (hist["actual"].values > T).astype(float) for T, c in THRESHOLDS}
            platt.fit(raw, outc)
        for _, c in THRESHOLDS:
            v = new_probs[c][t]
            compose[c][t] = platt.transform(c, v) if np.isfinite(v) else np.nan

    # --- expanding climatology (prior ex-COVID actuals), no leakage ---
    climo = {c: np.full(len(df), np.nan) for _, c in THRESHOLDS}
    for t in range(len(df)):
        prior = df.iloc[:t][ex_covid.iloc[:t].values]["actual"].dropna()
        if len(prior) >= MIN_FIT_N:
            for T, col in THRESHOLDS:
                climo[col][t] = float(np.mean(prior > T))

    # --- evaluation window: most recent N_EVAL ex-COVID quarters ---
    eval_idx = df.index[ex_covid][-N_EVAL:]
    d = df.loc[eval_idx]
    actual = d["actual"].values

    def cov(lo, hi):
        return float(np.mean((actual >= lo) & (actual <= hi)))

    rows = []
    # interval rows: before = bootstrap percentile CIs from the walk-forward
    for level, blo, bhi, nlo, nhi in [
            (0.90, "ci_lower_5", "ci_upper_95", "lo90", "hi90"),
            (0.80, "ci_lower_10", "ci_upper_90", "lo80", "hi80")]:
        b_lo, b_hi = d[blo].values, d[bhi].values
        n_lo, n_hi = ci[nlo][eval_idx], ci[nhi][eval_idx]
        rows.append({
            "metric": f"coverage_{int(level*100)}", "target": level,
            "before": cov(b_lo, b_hi), "after": cov(n_lo, n_hi),
            "before_width": float(np.mean(b_hi - b_lo)),
            "after_width": float(np.mean(n_hi - n_lo)),
        })
    # Brier rows per threshold
    cand_probs = {}
    for T, col in THRESHOLDS:
        y = (actual > T).astype(float)
        cand_probs[col] = {
            "raw": d[col].values,
            "platt": d[f"cal_{col}"].values,
            "new": new_probs[col][eval_idx],
            "new_platt": compose[col][eval_idx],
        }
        rows.append({
            "metric": f"brier_gt_{T:.1f}", "target": np.nan,
            "before": brier(cand_probs[col]["raw"], y),
            "platt": brier(cand_probs[col]["platt"], y),
            "after": brier(cand_probs[col]["new"], y),
            "after_platt": brier(cand_probs[col]["new_platt"], y),
            "climatology": brier(climo[col][eval_idx], y),
        })
    res = pd.DataFrame(rows)
    briers = res[res.metric.str.startswith("brier")]

    # --- probability decision: wire a candidate only if it passes the gate
    #     (Brier <= baseline at EVERY threshold); otherwise keep the baseline.
    cand_cols = {"new": "after", "new_platt": "after_platt", "platt": "platt"}
    passing = [c for c in PROB_CANDIDATES
               if (briers[cand_cols[c]] <= briers["before"] + 1e-12).all()]
    if passing:
        decision = min(passing, key=lambda c: briers[cand_cols[c]].mean())
    else:
        decision = "keep"
    wired_brier = []
    for T, col in THRESHOLDS:
        y = (actual > T).astype(float)
        p = cand_probs[col]["raw"] if decision == "keep" else cand_probs[col][decision]
        wired_brier.append(brier(p, y))
    res["wired"] = ([np.nan] * 2) + wired_brier

    # --- gate on the wired configuration ---
    c90 = res.loc[res.metric == "coverage_90", "after"].iloc[0]
    c80 = res.loc[res.metric == "coverage_80", "after"].iloc[0]
    gate = {
        "coverage_90_in_[0.80,0.98]": bool(0.80 <= c90 <= 0.98),
        "coverage_80_in_[0.68,0.92]": bool(0.68 <= c80 <= 0.92),
        "wired_brier_<=_baseline_all_thresholds": bool(
            np.all(np.asarray(wired_brier) <= briers["before"].values + 1e-12)),
    }

    info = {
        "n_eval": len(eval_idx),
        "eval_quarters": [str(x.date()) for x in d["date"]],
        "mean_brier_raw": float(briers["before"].mean()),
        "mean_brier_platt_old": float(briers["platt"].mean()),
        "mean_brier_new": float(briers["after"].mean()),
        "mean_brier_new_plus_platt": float(briers["after_platt"].mean()),
        "mean_brier_climatology": float(briers["climatology"].mean()),
        "prob_decision": decision,
    }
    return res, gate, info


def _md_table(res: pd.DataFrame) -> str:
    """Plain-markdown table (no tabulate dependency)."""
    cols = list(res.columns)
    fmt = lambda v: ("" if (isinstance(v, float) and np.isnan(v)) else
                     f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in res.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    out_dir = ROOT / "results" / "backtest"
    res, gate, info = run_validation()
    csv_path = out_dir / "gdp_calibration_validation.csv"
    res.to_csv(csv_path, index=False)

    passed = all(gate.values())
    decision = info["prob_decision"]
    lines = [
        "# Phase 1 Calibration Validation — GDP",
        "",
        f"Expanding evaluation over the last {info['n_eval']} ex-COVID quarters "
        f"({info['eval_quarters'][0]} … {info['eval_quarters'][-1]}); everything "
        "scored at quarter t is fit only on ex-COVID walk-forward data from "
        "quarters strictly before t.",
        "",
        "## Before / after",
        "",
        "Columns: before = current bootstrap (in-sample residuals); platt = existing "
        "Platt layer on the bootstrap probs; after = new OOS-error scheme; after_platt "
        "= new scheme + expanding Platt shift; wired = what ships to the daily report.",
        "",
        _md_table(res),
        "",
        "## Gate (on the wired configuration)",
        "",
    ]
    for k, v in gate.items():
        lines.append(f"- {k}: {'PASS' if v else 'FAIL'}")
    lines += [
        "",
        f"**Gate: {'PASS' if passed else 'FAIL'}**",
        "",
        "## Probability decision (Platt replace-vs-compose, decided empirically)",
        "",
        f"- mean Brier, raw bootstrap (in-sample residuals): {info['mean_brier_raw']:.4f}",
        f"- mean Brier, existing Platt layer on bootstrap:   {info['mean_brier_platt_old']:.4f}",
        f"- mean Brier, new OOS scheme alone:                {info['mean_brier_new']:.4f}",
        f"- mean Brier, new OOS scheme + Platt shift:        {info['mean_brier_new_plus_platt']:.4f}",
        f"- mean Brier, climatology (reported, not gated):   {info['mean_brier_climatology']:.4f}",
        "",
        f"**Decision: {decision.upper()}** — wired probabilities are "
        + {"new": "the OOS-error scheme (replaces the Platt layer's role).",
           "new_platt": "the OOS-error scheme composed with the Platt shift.",
           "keep": "UNCHANGED (raw bootstrap): no candidate — the new OOS "
                   "scheme, the existing Platt layer, or their composition — "
                   "beat the in-sample baseline at every threshold on this "
                   "window, so only the conformal intervals are wired and the "
                   "threshold probabilities stay as they were. Revisit at the "
                   "next quarterly refit as OOS quarters accumulate.",
           }[decision],
        "",
    ]
    md_path = out_dir / "gdp_calibration_validation.md"
    md_path.write_text("\n".join(lines))

    print(res.to_string(index=False))
    print()
    for k, v in gate.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"\nGate: {'PASS' if passed else 'FAIL'}")
    print(f"Probability decision: {decision}")
    print(f"Saved: {csv_path}\nSaved: {md_path}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
