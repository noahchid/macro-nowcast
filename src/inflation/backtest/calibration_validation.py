#!/usr/bin/env python3
"""
calibration_validation.py — Phase-1 Validation Gate
====================================================
Expanding evaluation of the OOS-error calibrator over the most recent
24 months of walk-forward results, never fitting on the evaluation point or
later. Compares against the in-sample-residual bootstrap baseline it replaces.

Gate (per the common spec):
  - 90% CI empirical coverage in [80%, 98%]; 80% CI in [68%, 92%]
  - Brier at each threshold <= the in-sample-residual baseline
  - Brier vs climatology reported for honesty (not gated)

Writes:
  results/backtest/inflation_calibration_validation.csv  (before/after table)
  results/backtest/inflation_calibration_validation.md   (summary + gate verdict)

Usage:
    PYTHONPATH=src python3 src/backtest/calibration_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from shared.calibration import validate_calibration
from inflation.nowcast.calibration_store import (
    COVID_EXCLUDE,
    PROB_THRESHOLDS,
    WALKFORWARD_CSV,
    load_error_frame,
)

OUT_CSV = ROOT / "results" / "backtest" / "inflation_calibration_validation.csv"
OUT_MD = ROOT / "results" / "backtest" / "inflation_calibration_validation.md"

EVAL_MONTHS = 24
CONFIDENCES = (0.90, 0.80)
GATES = {0.90: (0.80, 0.98), 0.80: (0.68, 0.92)}


def _climatology_brier(wf: pd.DataFrame, eval_mask: pd.Series,
                       threshold: float) -> float:
    """Same-horizon prior-target frequency under the legacy train-end proxy.

    This is not verified release-time availability.
    """
    briers = []
    for _, row in wf[eval_mask].iterrows():
        hist = wf[(wf["forecast_date"] <= row["train_end"])
                  & (wf["forecast_date"] < row["forecast_date"])
                  & (wf["horizon"] == row["horizon"])].dropna(subset=["actual_headline"])
        outcome = float(row["actual_headline"] > threshold)
        if len(hist) == 0:
            continue
        p = float((hist["actual_headline"] > threshold).mean())
        briers.append((p - outcome) ** 2)
    return float(np.mean(briers)) if briers else np.nan


def passes_gate(table: pd.DataFrame) -> bool:
    """Enforce all documented coverage and headline Brier requirements.

    Missing, duplicate or nonfinite metrics fail closed; threshold exceptions
    remain visible in the report but cannot silently produce a successful exit.
    """
    def metric(series, name):
        selected = table[(table["series"] == series) & (table["metric"] == name)]
        return selected.iloc[0] if len(selected) == 1 else None

    if not {"series", "metric", "before", "after"} <= set(table):
        return False
    if "excluded_n" in table and (not np.isfinite(table.excluded_n).all() or (table.excluded_n != 0).any()):
        return False
    if "n" in table and (not np.isfinite(table.n).all() or (table.n <= 0).any()):
        return False
    for series in ("headline", "core"):
        for confidence, (lower, upper) in GATES.items():
            row = metric(series, f"coverage_{int(confidence * 100)}")
            if row is None or not np.isfinite(row["after"]) or not lower <= row["after"] <= upper:
                return False
    for threshold in PROB_THRESHOLDS:
        row = metric("headline", f"brier_gt_{threshold:.2f}")
        if row is None or not np.isfinite([row["before"], row["after"]]).all():
            return False
        if row["after"] > row["before"] + 1e-12:
            return False
    return True


def paired_evaluation(wf, details, eval_start):
    """One finite cohort for baseline and both calibrated series; fail on bad keys."""
    keys = ['forecast_date', 'train_end', 'horizon']
    base = wf[wf.forecast_date >= pd.Timestamp(eval_start)].copy().set_index(keys)
    if not base.index.is_unique:
        raise ValueError('Duplicate baseline calibration keys')
    aligned = {}
    valid = pd.Series(True, index=base.index)
    required = [f'prob_gt_{c:.2f}' for c in PROB_THRESHOLDS]
    for series in ('headline', 'core'):
        required += [f'actual_{series}', f'predicted_{series}', f'{series}_lower', f'{series}_upper']
    valid &= np.isfinite(base[required]).all(axis=1)
    valid &= base[[f'prob_gt_{c:.2f}' for c in PROB_THRESHOLDS]].ge(0).all(axis=1)
    valid &= base[[f'prob_gt_{c:.2f}' for c in PROB_THRESHOLDS]].le(1).all(axis=1)
    for series in ('headline', 'core'):
        d = details[series].rename(columns={'date': 'forecast_date', 'known_time': 'train_end'}).set_index(keys)
        if not d.index.is_unique:
            raise ValueError('Duplicate calibrated evaluation keys')
        d = d.reindex(base.index)
        present = d.actual.notna()
        if not np.isclose(d.loc[present, 'actual'], base.loc[present, f'actual_{series}'], equal_nan=False).all():
            raise ValueError('Mismatched calibration actuals')
        present_forecast = d.forecast.notna()
        if not np.isclose(d.loc[present_forecast, 'forecast'], base.loc[present_forecast, f'predicted_{series}'], equal_nan=False).all():
            raise ValueError('Mismatched calibration forecasts')
        fields = ['actual', 'forecast'] + [f'{bound}_{conf}' for conf in CONFIDENCES for bound in ('lower', 'upper')]
        if series == 'headline':
            fields += [f'cal_prob_{c}' for c in PROB_THRESHOLDS]
            probs = d[[f'cal_prob_{c}' for c in PROB_THRESHOLDS]]
            valid &= probs.ge(0).all(axis=1) & probs.le(1).all(axis=1)
        valid &= np.isfinite(d[fields]).all(axis=1)
        valid &= base[f'{series}_lower'] <= base[f'{series}_upper']
        for conf in CONFIDENCES:
            valid &= d[f'lower_{conf}'] <= d[f'upper_{conf}']
        # Derive metrics from the paired primitives, not stale stored summaries.
        for conf in CONFIDENCES:
            d[f'covered_{conf}'] = d.actual.between(d[f'lower_{conf}'], d[f'upper_{conf}']).astype(float)
            d[f'width_{conf}'] = d[f'upper_{conf}'] - d[f'lower_{conf}']
        for c in PROB_THRESHOLDS:
            if f'cal_prob_{c}' in d:
                d[f'brier_{c}'] = (d[f'cal_prob_{c}'] - (d.actual > c).astype(float))**2
        aligned[series] = d
    audit = {'requested_rows': len(base), 'paired_rows': int(valid.sum()),
             'excluded_rows': int((~valid).sum())}
    base = base.loc[valid].reset_index()
    paired = {series: d.loc[valid].reset_index().rename(columns={'forecast_date': 'date', 'train_end': 'known_time'})
              for series, d in aligned.items()}
    return base, paired, audit


def main() -> int:
    wf = pd.read_csv(WALKFORWARD_CSV, parse_dates=["train_end", "forecast_date"])
    eval_start = wf["forecast_date"].max() - pd.DateOffset(months=EVAL_MONTHS - 1)
    eval_mask = wf["forecast_date"] >= eval_start
    print(f"Evaluation window: {eval_start.date()} .. "
          f"{wf['forecast_date'].max().date()}  (n={eval_mask.sum()} rows)")

    rows = []
    details = {}

    for series in ("headline", "core"):
        frame = load_error_frame(series)
        # Validation uses walk-forward rows only (recaps postdate it anyway)
        frame = frame[frame["date"] <= wf["forecast_date"].max()]
        detail = validate_calibration(
            frame, PROB_THRESHOLDS, eval_start=eval_start,
            confidences=CONFIDENCES, exclude_windows=COVID_EXCLUDE,
        )
        details[series] = detail

    base, details, cohort = paired_evaluation(wf, details, eval_start)
    print(f"Paired cohort: {cohort}")
    for series in ("headline", "core"):
        detail = details[series]
        base_cov = base[f"actual_{series}"].between(base[f"{series}_lower"], base[f"{series}_upper"]).mean()
        base_width = (base[f"{series}_upper"] - base[f"{series}_lower"]).mean()

        for conf in CONFIDENCES:
            rows.append({
                "series": series, "metric": f"coverage_{int(conf*100)}",
                "before": base_cov if conf == 0.90 else np.nan,
                "after": detail[f"covered_{conf}"].mean(),
                "n": len(detail),
            })
            rows.append({
                "series": series, "metric": f"width_{int(conf*100)}",
                "before": base_width if conf == 0.90 else np.nan,
                "after": detail[f"width_{conf}"].mean(),
                "n": len(detail),
            })
        # Per-horizon 90% coverage (diagnostic)
        for h, grp in detail.groupby("horizon"):
            base_h = base[base["horizon"] == h]
            rows.append({
                "series": series, "metric": f"coverage_90_h{h}",
                "before": base_h[f"actual_{series}"].between(base_h[f"{series}_lower"], base_h[f"{series}_upper"]).mean(),
                "after": grp["covered_0.9"].mean(),
                "n": len(grp),
            })

    # Threshold probabilities are headline-only (the report's table)
    detail = details["headline"]
    paired_keys = pd.MultiIndex.from_frame(base[["forecast_date", "train_end", "horizon"]])
    paired_mask = pd.MultiIndex.from_frame(wf[["forecast_date", "train_end", "horizon"]]).isin(paired_keys)
    for c in PROB_THRESHOLDS:
        key = f"prob_gt_{c:.2f}"
        base_brier = ((base[key] - (base["actual_headline"] > c).astype(float)) ** 2).mean()
        rows.append({
            "series": "headline", "metric": f"brier_gt_{c:.2f}",
            "before": base_brier,
            "after": detail[f"brier_{c}"].mean(),
            "climatology": _climatology_brier(wf, paired_mask, c),
            "events": int((base.actual_headline > c).sum()),
            "target_months": int(base.forecast_date.nunique()),
            "n": len(detail),
        })

    table = pd.DataFrame(rows)
    table["requested_n"] = cohort["requested_rows"]
    table["excluded_n"] = cohort["excluded_rows"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)

    # ── Gate verdict ─────────────────────────────────────────────────────────
    failures = []
    for series in ("headline", "core"):
        for conf, (lo, hi) in GATES.items():
            cov = details[series][f"covered_{conf}"].mean()
            ok = lo <= cov <= hi
            print(f"  {series:9s} {int(conf*100)}% coverage: {cov:.1%}  "
                  f"gate [{lo:.0%}, {hi:.0%}]  {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"{series} {int(conf*100)}% coverage {cov:.1%}")

    brier_notes = []
    for c in PROB_THRESHOLDS:
        r = table[(table["metric"] == f"brier_gt_{c:.2f}")].iloc[0]
        ok = r["after"] <= r["before"] + 1e-12
        verdict = "PASS" if ok else "FAIL"
        print(f"  brier >{c:.2f}: before {r['before']:.5f}  after {r['after']:.5f}  "
              f"clim {r['climatology']:.5f}  {verdict}")
        if not ok:
            brier_notes.append(
                f"P(>{c:.2f}): after {r['after']:.6f} vs baseline {r['before']:.6f}")

    passed = passes_gate(table)

    # ── Markdown summary ─────────────────────────────────────────────────────
    md = ["# Phase 1 Calibration Validation",
          "",
          f"Expanding evaluation over the last {EVAL_MONTHS} months of "
          f"walk-forward results ({eval_start.date()} .. "
          f"{wf['forecast_date'].max().date()}), horizons 1-3, COVID window "
          "excluded from the error store. The calibrator at each point is fit "
          "only on errors / probability-outcome pairs dated on or before that "
          "point's train_end under the legacy target-clock proxy. Historical release timestamps are unavailable.",
          "",
          f"Common finite cohort: {cohort}. Legacy target-clock/revised-data evidence; not a current-model release-vintage promotion gate.",
          "",
          "Before = in-sample-residual bootstrap (the system this replaces). "
          "After = split-conformal intervals + t-blend/isotonic probabilities "
          "from out-of-sample errors.",
          "",
          "| series | metric | before | after | climatology | n |",
          "|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        clim = f"{r['climatology']:.5f}" if "climatology" in r and pd.notna(r.get("climatology")) else ""
        before = f"{r['before']:.4f}" if pd.notna(r["before"]) else "—"
        md.append(f"| {r['series']} | {r['metric']} | {before} | "
                  f"{r['after']:.4f} | {clim} | {int(r['n'])} |")
    md += ["", "## Gate",
           f"- 90%/80% coverage gates: "
           f"{'ALL PASS' if not failures else 'FAIL: ' + '; '.join(failures)}"]
    if brier_notes:
        md += ["- Brier-vs-baseline exceptions: " + "; ".join(brier_notes),
               "",
               "  Threshold regressions remain failures. Sparse or zero-event "
               "evaluation windows cannot establish tail reliability. The "
               "legacy baseline and calibrated policy must be assessed on "
               "additional untouched, dated release evidence before promotion."]
    else:
        md += ["- Brier <= in-sample-residual baseline at every threshold: PASS"]
    md += ["- Climatology Brier reported for honesty (not gated).",
           "- Historical explanations do not waive coverage or Brier requirements.",
           "", f"**Overall gate: {'PASS' if passed else 'FAIL'}**", ""]
    OUT_MD.write_text("\n".join(md))

    print(f"\nSaved: {OUT_CSV}\nSaved: {OUT_MD}")
    if not passed:
        print("GATE FAILED")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
