from __future__ import annotations

"""
restate_history.py — Restate the daily nowcast history on the corrected basis
==============================================================================
The published daily_nowcast_history.csv was generated with the old (buggy-weight)
models, and daily_update is not vintage-aware (it would leak future data on replay).
This script restates the series for the current quarter using:
  - the CURRENT fitted bundle (corrected weights + conditional interval), and
  - publication-lag masking + daily-data masking per reference date (real-time correct).

It archives the old history and writes a clean, vintage-correct, new-basis series.

    PYTHONPATH=src python src/backtest/restate_history.py
"""

import pickle
import shutil
from pathlib import Path

import pandas as pd

from gdp.backtest.nowcast_trajectory import _mask_monthly, _mask_daily
from gdp.nowcast.daily_engine import DailyNowcastEngine
from gdp.nowcast.calibration import conditional_band

from shared.paths import ROOT
DP = ROOT / "data" / "processed"


def main():
    hist_path = DP / "gdp_daily_nowcast_history.csv"
    old = pd.read_csv(hist_path) if hist_path.exists() else None
    if old is None or len(old) == 0:
        print("No history to restate.")
        return
    dates = pd.to_datetime(old["date"]).sort_values().unique()

    bundle = pickle.load(open(DP / "gdp_models.pkl", "rb"))
    engine = DailyNowcastEngine(
        bundle["bridge_models"], bundle["factor_model"], bundle["ensemble"],
        bundle["aggregator"], {}, kalman_model=bundle.get("kalman_model"),
    )
    cscale = bundle.get("conditional_scale")
    macro = pd.read_csv(DP / "gdp_monthly.csv", index_col="date", parse_dates=True)
    quarterly = pd.read_csv(DP / "gdp_quarterly.csv", index_col="date", parse_dates=True)
    target_cols = [c for c in quarterly.columns if c.endswith("_growth")]
    try:
        daily_hf = pd.read_parquet(DP / "gdp_daily_hf.parquet")
    except Exception:
        daily_hf = pd.DataFrame()

    rows = []
    ewma_dis = None        # causal EWMA of model disagreement (damps daily whipsaw)
    SMOOTH_ALPHA = 2 / 7   # span ~6
    for ts in dates:
        ref = pd.Timestamp(ts)
        m_mask = _mask_monthly(macro, ref)          # only data published by ref
        d_mask = _mask_daily(daily_hf, ref)
        if len(m_mask) == 0:
            continue
        qpred = m_mask.resample("QS").mean()
        merged_mask = qpred.join(quarterly[target_cols], how="left")
        # blank the current (unreleased) quarter's targets
        cur_q = qpred.index[-1]
        if cur_q in merged_mask.index:
            merged_mask.loc[cur_q, target_cols] = pd.NA
        try:
            res = engine.compute_nowcast(merged_mask, m_mask, d_mask, ref, n_boot=2000)
        except Exception as e:
            print(f"  {ref.date()}: skip ({e})")
            continue
        ci_lo, ci_hi = res.ci_lower, res.ci_upper
        if cscale:  # apply the conditional interval (same as live)
            vals = [v for v in (res.bridge_headline, res.factor_headline, res.kalman_headline)
                    if v is not None and pd.notna(v)]
            if len(vals) >= 2:
                raw_dis = max(vals) - min(vals)
                ewma_dis = raw_dis if ewma_dis is None else (
                    SMOOTH_ALPHA * raw_dis + (1 - SMOOTH_ALPHA) * ewma_dis)
                bw = conditional_band(ewma_dis, cscale)
                if pd.notna(bw):
                    ci_lo, ci_hi = res.ensemble_headline - bw, res.ensemble_headline + bw
        row = {"date": ref.strftime("%Y-%m-%d"), "headline": res.ensemble_headline,
               "ci_lower": ci_lo, "ci_upper": ci_hi}
        row.update(res.component_forecasts)
        rows.append(row)

    restated = pd.DataFrame(rows)
    # persist the final EWMA disagreement so the live daily continues smoothly
    if ewma_dis is not None:
        import json
        (DP / "gdp_cond_state.json").write_text(json.dumps({"disagreement_ewma": ewma_dis}))
    # archive old, write restated
    archive = DP / "gdp_daily_nowcast_history_pre_restate.csv"
    shutil.copy(hist_path, archive)
    restated.to_csv(hist_path, index=False)
    print(f"Restated {len(restated)} rows on corrected basis (old archived -> {archive.name})")
    print(restated[["date", "headline", "ci_lower", "ci_upper"]].head(3).to_string(index=False))
    print("...")
    print(restated[["date", "headline", "ci_lower", "ci_upper"]].tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
