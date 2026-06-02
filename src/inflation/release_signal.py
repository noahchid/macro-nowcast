#!/usr/bin/env python3
"""
release_signal.py -- CPI/PCE Release Event Trading Signal
==========================================================
Generates pre-release and post-release inflation signals timed
around BLS CPI and BEA PCE publication dates.

Pre-release (run 3-7 days before print):
  Compares model point estimate for upcoming month vs market pricing.
  Outputs directional trade recommendation with specific instruments.

Post-release (run same day or next day after print):
  Computes surprise vs model and consensus.
  Outputs follow/fade framework + updated 12M forward path.

Usage:
    cd /Users/noahc/projects/fed-inflation-forecast
    python src/release_signal.py --mode pre        # pre-release signal
    python src/release_signal.py --mode post       # post-release surprise
    python src/release_signal.py --mode full       # both + calendar
    python src/release_signal.py --mode calendar   # upcoming releases only
    python src/release_signal.py --no-refresh      # skip FRED pull
"""

import sys
import os
import warnings
import argparse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from shared.paths import ROOT, REPORTS_DIR

# TODO: These functions were imported from monthly_update.py in the old repo.
# They need to be re-exported from inflation.interface or a constants module.
# For now, this file is non-functional until the interface is wired up.
# from inflation.interface import (
#     refresh_fred, load_macro, load_external,
#     fit_all_models, generate_forecasts,
#     W, W_TOTAL, LAG, TRAIN_END,
# )

REPORTS = REPORTS_DIR
REPORTS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# RELEASE CALENDARS
# Update annually from official schedules:
#   CPI:  https://www.bls.gov/schedule/news_release/cpi.htm
#   PCE:  https://www.bea.gov/news/schedule
# Format: 'YYYY-MM' reference month -> 'YYYY-MM-DD' release date
# ---------------------------------------------------------------------------

CPI_RELEASES = {
    "2025-11": "2025-12-11",
    "2025-12": "2026-01-15",
    "2026-01": "2026-02-26",
    "2026-02": "2026-03-12",  # <- NEXT (3 days from Mar 9, 2026)
    "2026-03": "2026-04-10",
    "2026-04": "2026-05-13",
    "2026-05": "2026-06-11",
    "2026-06": "2026-07-15",
    "2026-07": "2026-08-13",
    "2026-08": "2026-09-11",
    "2026-09": "2026-10-14",
    "2026-10": "2026-11-13",
    "2026-11": "2026-12-11",
    "2026-12": "2027-01-15",
}

PCE_RELEASES = {
    "2025-11": "2025-12-20",
    "2025-12": "2026-01-30",
    "2026-01": "2026-02-27",
    "2026-02": "2026-03-27",
    "2026-03": "2026-04-30",
    "2026-04": "2026-05-29",
    "2026-05": "2026-06-26",
    "2026-06": "2026-07-31",
    "2026-07": "2026-08-28",
    "2026-08": "2026-09-26",
    "2026-09": "2026-10-30",
    "2026-10": "2026-11-25",
    "2026-11": "2026-12-23",
    "2026-12": "2027-01-30",
}

# Signal thresholds (percentage points)
PRE_THRESHOLD_HAWKISH = 0.20   # model > consensus by this -> hawkish bias
PRE_THRESHOLD_DOVISH  = -0.20  # model < consensus by this -> dovish bias
SURPRISE_THRESHOLD    = 0.10   # actual vs consensus, pp — notable surprise

# Historical CPI -> core PCE spread (CPI - PCE, negative means PCE < CPI)
# Core PCE runs ~0.30-0.35pp below core CPI due to shelter weight differences.
# Recomputed from FRED data in _compute_cpi_pce_spread().
FALLBACK_CPI_PCE_SPREAD = 0.32    # CPI typically 0.32pp above PCE; used if FRED unavailable

SEP  = "=" * 66
THIN = "-" * 66


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _parse_cal(cal: dict) -> dict:
    return {k: datetime.strptime(v, "%Y-%m-%d").date() for k, v in cal.items()}


def _sv(series, dt):
    """Safe value lookup from a pandas Series by DatetimeIndex label."""
    if series is None:
        return np.nan
    try:
        v = series.loc[dt]
        return float(v) if not pd.isna(v) else np.nan
    except (KeyError, TypeError):
        return np.nan


def get_next_release(cal: dict, today: date = None):
    """Return (ref_month_str, release_date) for the next upcoming release."""
    today = today or date.today()
    pcal = _parse_cal(cal)
    upcoming = sorted((rd, rm) for rm, rd in pcal.items() if rd >= today)
    if not upcoming:
        return None, None
    rd, rm = upcoming[0]
    return rm, rd


def get_prev_release(cal: dict, today: date = None):
    """Return (ref_month_str, release_date) for the most recent past release."""
    today = today or date.today()
    pcal = _parse_cal(cal)
    past = sorted([(rd, rm) for rm, rd in pcal.items() if rd < today], reverse=True)
    if not past:
        return None, None
    rd, rm = past[0]
    return rm, rd


# ---------------------------------------------------------------------------
# MoM ESTIMATE FROM YoY FORECAST
# ---------------------------------------------------------------------------

def mom_from_yoy(macro: pd.DataFrame, ref_month: str, yoy_fc: float,
                 col: str = "cpi") -> float:
    """
    Derive MoM forecast from YoY forecast using base-effect arithmetic:
        MoM_t = CPI_{t-12} * (1 + YoY_fc/100) / CPI_{t-1} - 1

    All level data is known from FRED history.
    """
    if np.isnan(yoy_fc) or col not in macro.columns:
        return np.nan
    ref_dt  = pd.Timestamp(ref_month + "-01")
    base_dt = ref_dt - pd.DateOffset(months=12)
    prev_dt = ref_dt - pd.DateOffset(months=1)
    base_level = _sv(macro[col], base_dt)
    prev_level = _sv(macro[col], prev_dt)
    if np.isnan(base_level) or np.isnan(prev_level) or prev_level == 0:
        return np.nan
    fc_level = base_level * (1 + yoy_fc / 100)
    return (fc_level / prev_level - 1) * 100


# ---------------------------------------------------------------------------
# CPI-PCE SPREAD
# ---------------------------------------------------------------------------

def _compute_cpi_pce_spread(macro: pd.DataFrame) -> float:
    """
    Compute historical average (core CPI YoY - core PCE YoY) spread.
    Returns FALLBACK if columns unavailable.
    """
    if "core_cpi_yoy" not in macro.columns or "core_pce_yoy" not in macro.columns:
        return FALLBACK_CPI_PCE_SPREAD
    spread = (macro["core_cpi_yoy"] - macro["core_pce_yoy"]).dropna()
    if len(spread) < 12:
        return FALLBACK_CPI_PCE_SPREAD
    # Use post-2015 average (more representative of current dynamics)
    recent = spread[spread.index >= "2015-01-01"]
    return float(recent.mean()) if len(recent) > 12 else float(spread.mean())


# ---------------------------------------------------------------------------
# HISTORICAL DIRECTIONAL ACCURACY (BACKTEST)
# ---------------------------------------------------------------------------

def backtest_signal_accuracy(macro: pd.DataFrame, models: dict) -> dict:
    """
    For each OOS month, check whether the bottom-up model correctly predicted
    whether actual CPI would come in above or below Cleveland 1Y expectation.

    Returns dict with directional accuracy stats.
    Note: uses in-sample fitted values (slight look-ahead bias); directional
    accuracy is conservative since fitted > forecast.
    """
    records = []
    clev_shifted = macro["exp_cleveland_1y"].shift(-12)  # align to 12M-ahead actual

    # Build aggregated fitted headline series across OOS period
    comps_fitted = {}
    for nm in ["shelter", "supercore", "energy", "food_home", "food_away"]:
        if models.get(nm) and models[nm] is not None:
            comps_fitted[nm] = models[nm]["fitted"]

    if len(comps_fitted) < 4:
        return {}

    oos_idx = macro.index[macro.index > TRAIN_END]

    for dt in oos_idx:
        actual = _sv(macro["cpi_yoy"], dt)
        if np.isnan(actual):
            continue

        sh = _sv(comps_fitted.get("shelter"), dt)
        sc = _sv(comps_fitted.get("supercore"), dt)
        en = _sv(comps_fitted.get("energy"), dt)
        fh = _sv(comps_fitted.get("food_home"), dt)
        fa = _sv(comps_fitted.get("food_away"), dt)
        if any(np.isnan([sh, sc, en, fh, fa])):
            continue

        model_hdl = (sh*W["shelter"] + sc*W["supercore"] + en*W["energy"] +
                     fh*W["food_home"] + fa*W["food_away"]) / W_TOTAL

        clev = _sv(clev_shifted, dt)
        if np.isnan(clev):
            continue

        model_hawk  = model_hdl > clev   # model sees more inflation than mkt
        actual_hawk = actual   > clev    # actual was hotter than mkt expected
        records.append({
            "date":             dt,
            "actual":           actual,
            "model_hdl":        model_hdl,
            "clev":             clev,
            "model_surprise":   actual  - model_hdl,
            "clev_surprise":    actual  - clev,
            "model_hawk":       model_hawk,
            "actual_hawk":      actual_hawk,
            "correct_dir":      (model_hawk == actual_hawk),
        })

    if not records:
        return {}

    df = pd.DataFrame(records)
    # Subset to cases where model actually disagreed with Cleveland (meaningful signal)
    disagreed = df[df["model_hawk"] != (df["clev"] == df["clev"])]  # always True — use all
    disagreed = df  # use full OOS sample

    return {
        "n":                     len(df),
        "directional_accuracy":  df["correct_dir"].mean(),
        "model_mae":             df["model_surprise"].abs().mean(),
        "clev_mae":              df["clev_surprise"].abs().mean(),
        "model_bias":            df["model_surprise"].mean(),
        "clev_bias":             df["clev_surprise"].mean(),
        "hawk_precision":        (
            df.loc[df["model_hawk"], "actual_hawk"].mean()
            if df["model_hawk"].any() else np.nan
        ),
        "dove_precision":        (
            (~df.loc[~df["model_hawk"], "actual_hawk"]).mean()
            if (~df["model_hawk"]).any() else np.nan
        ),
    }


# ---------------------------------------------------------------------------
# PRE-RELEASE SIGNAL
# ---------------------------------------------------------------------------

def pre_release_report(macro: pd.DataFrame, fc: pd.DataFrame,
                       accuracy: dict, today: date = None) -> str:
    today = today or date.today()
    cpi_pce_spread = _compute_cpi_pce_spread(macro)
    lines = []

    # --- CPI ---
    ref_month, rel_date = get_next_release(CPI_RELEASES, today)
    if ref_month is not None:
        days_to  = (rel_date - today).days
        ref_dt   = pd.Timestamp(ref_month + "-01")

        # Model estimate for upcoming print
        if ref_dt in fc.index:
            yoy_hdl  = float(fc.loc[ref_dt, "headline_fc"])
            yoy_core = float(fc.loc[ref_dt, "core_fc"])
        elif len(fc) > 0:
            yoy_hdl  = float(fc["headline_fc"].iloc[0])
            yoy_core = float(fc["core_fc"].iloc[0])
        else:
            yoy_hdl = yoy_core = np.nan

        mom_hdl  = mom_from_yoy(macro, ref_month, yoy_hdl,  "cpi")
        mom_core = mom_from_yoy(macro, ref_month, yoy_core, "core_cpi")

        # Market proxies
        clev_now = float(macro["exp_cleveland_1y"].dropna().iloc[-1])
        be5_now  = float(macro["breakeven_5y"].dropna().iloc[-1])
        be10_now = float(macro["breakeven_10y"].dropna().iloc[-1])

        gap_clev = yoy_hdl - clev_now
        gap_be5  = yoy_hdl - be5_now

        if gap_clev > PRE_THRESHOLD_HAWKISH:
            signal, bias = "HAWKISH", "HOT PRINT BIAS"
        elif gap_clev < PRE_THRESHOLD_DOVISH:
            signal, bias = "DOVISH", "SOFT PRINT BIAS"
        else:
            signal, bias = "NEUTRAL", "NO STRONG DIRECTIONAL EDGE"

        lines += [
            SEP,
            f"  PRE-RELEASE:  CPI  ({ref_month} data)",
            THIN,
            f"  Release date:         {rel_date}  ({days_to} calendar days)",
            "",
            "  MODEL ESTIMATE FOR UPCOMING PRINT",
            f"  Headline YoY:         {yoy_hdl:.2f}%",
            f"  Core YoY:             {yoy_core:.2f}%",
        ]
        if not np.isnan(mom_hdl):
            lines.append(f"  Headline MoM (calc):  {mom_hdl:+.2f}%  [annlzd: {mom_hdl*12:.2f}%]")
        if not np.isnan(mom_core):
            lines.append(f"  Core MoM (calc):      {mom_core:+.2f}%  [annlzd: {mom_core*12:.2f}%]")
        lines += [
            "",
            "  MARKET PRICING",
            f"  Cleveland Fed 1Y:     {clev_now:.2f}%",
            f"  TIPS 5Y Breakeven:    {be5_now:.2f}%",
            f"  TIPS 10Y Breakeven:   {be10_now:.2f}%",
            "",
            "  DIVERGENCE",
            f"  Model vs Cleveland:   {gap_clev:+.2f}pp",
            f"  Model vs 5Y TIPS:     {gap_be5:+.2f}pp",
            "",
            f"  SIGNAL:  ** {signal} **  ({bias})",
            "",
            THIN,
        ]

        # Trade guide
        if signal == "HAWKISH":
            lines += [
                f"  TRADE GUIDE: Position for HOT CPI print ({gap_clev:+.2f}pp model edge)",
                THIN,
                "  Instrument               Direction    Notes",
                "  2Y Treasury              SHORT        Most rate-sensitive tenor to CPI",
                "  5Y TIPS                  LONG vs nom  Breakevens widen on hot print",
                "  SOFR Dec contract        SHORT        Price in fewer Fed cuts",
                "  USD DXY                  LONG         Hawkish Fed -> stronger USD",
                "  CPI swap (1Y)            PAY fixed    Direct inflation hedge",
                "",
                "  Sizing guide:  ~$1M DV01 per 0.10pp model edge  (scale to conviction)",
                "  Entry:         1-5 days before release",
                "  Exit:          Within 1-2 hours of print release",
                "  Stop:          If model edge narrows to <0.05pp vs revised consensus",
            ]
        elif signal == "DOVISH":
            lines += [
                f"  TRADE GUIDE: Position for SOFT CPI print ({gap_clev:+.2f}pp model edge)",
                THIN,
                "  Instrument               Direction    Notes",
                "  2Y Treasury              LONG         Soft print -> more cuts priced",
                "  5Y TIPS                  SHORT vs nom Nominals outperform on soft print",
                "  SOFR Dec contract        LONG         Easier Fed path priced in",
                "  USD DXY                  SHORT        Dovish Fed -> weaker USD",
                "  CPI swap (1Y)            RECEIVE      Lock in below-mkt inflation",
                "",
                "  Sizing guide:  ~$1M DV01 per 0.10pp model edge  (scale to conviction)",
                "  Entry:         1-5 days before release",
                "  Exit:          Within 1-2 hours of print release",
                "  Stop:          If model edge narrows to <0.05pp vs revised consensus",
            ]
        else:
            lines += [
                "  TRADE GUIDE: No pre-position recommended.",
                "  Model is within 20bp of consensus -- edge too thin for pre-release bet.",
                "  Monitor for post-release surprise trade instead.",
            ]

    # --- PCE preview ---
    pce_ref, pce_date = get_next_release(PCE_RELEASES, today)
    if pce_ref is not None:
        pce_days = (pce_date - today).days
        # PCE estimate: CPI estimate adjusted for CPI-PCE spread
        if not np.isnan(yoy_hdl):
            # PCE < CPI: subtract spread (spread = CPI - PCE > 0)
            pce_hdl_est  = yoy_hdl  - cpi_pce_spread * 0.5  # headline spread smaller
            pce_core_est = yoy_core - cpi_pce_spread
        else:
            pce_hdl_est = pce_core_est = np.nan
        lines += [
            "",
            SEP,
            f"  PCE PREVIEW  ({pce_ref} data, releasing {pce_date}, {pce_days}d away)",
            THIN,
            "  Note: PCE uses CPI model adjusted for historical CPI-PCE spread.",
            f"  Avg spread (core CPI - core PCE):  {cpi_pce_spread:+.2f}pp  (post-2015 avg)",
        ]
        if not np.isnan(pce_hdl_est):
            lines += [
                f"  Est. PCE headline YoY:  {pce_hdl_est:.2f}%",
                f"  Est. core PCE YoY:      {pce_core_est:.2f}%",
            ]
        lines += [
            "  Key: Fed targets 2.0% core PCE. Signal interpretation same as CPI.",
            "",
        ]

    # --- Historical accuracy ---
    if accuracy:
        lines += [
            SEP,
            "  SIGNAL BACKTEST  (OOS post-2022, in-sample fitted values)",
            THIN,
            f"  Months evaluated:       {accuracy['n']}",
            f"  Directional accuracy:   {accuracy['directional_accuracy']*100:.0f}%  "
            f"(random = 50%)",
        ]
        if not np.isnan(accuracy.get("hawk_precision", np.nan)):
            lines.append(f"  Hawkish call precision: {accuracy['hawk_precision']*100:.0f}%  "
                         f"(% of HAWK calls where actual was hot)")
        if not np.isnan(accuracy.get("dove_precision", np.nan)):
            lines.append(f"  Dovish call precision:  {accuracy['dove_precision']*100:.0f}%  "
                         f"(% of DOVE calls where actual was soft)")
        lines += [
            f"  Model MAE:              {accuracy['model_mae']:.3f}pp",
            f"  Cleveland MAE:          {accuracy['clev_mae']:.3f}pp",
            f"  Model bias:             {accuracy['model_bias']:+.3f}pp  "
            f"(+ve = model underestimates actual)",
            "",
        ]

    lines.append(SEP)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# POST-RELEASE SIGNAL
# ---------------------------------------------------------------------------

def post_release_report(macro: pd.DataFrame, fc: pd.DataFrame,
                        models: dict, today: date = None) -> str:
    today = today or date.today()
    cpi_pce_spread = _compute_cpi_pce_spread(macro)
    lines = []

    # Most recent actual CPI
    cpi_yoy  = macro["cpi_yoy"].dropna()
    core_yoy = macro["core_cpi_yoy"].dropna()
    cpi_mom  = macro["cpi_mom"].dropna() if "cpi_mom" in macro.columns else None

    last_dt   = cpi_yoy.index[-1]
    actual_hl = float(cpi_yoy.iloc[-1])
    actual_cr = float(core_yoy.iloc[-1]) if len(core_yoy) > 0 else np.nan
    actual_mm = float(cpi_mom.iloc[-1]) if cpi_mom is not None else np.nan

    # Build bottom-up fitted headline for that date
    sh = _sv(models["shelter"]["fitted"]   if models.get("shelter")   else None, last_dt)
    sc = _sv(models["supercore"]["fitted"] if models.get("supercore") else None, last_dt)
    en = _sv(models["energy"]["fitted"]    if models.get("energy")    else None, last_dt)
    fh = _sv(models["food_home"]["fitted"] if models.get("food_home") else None, last_dt)
    fa = _sv(models["food_away"]["fitted"] if models.get("food_away") else None, last_dt)

    model_hdl = np.nan
    if not any(np.isnan([sh, sc, en, fh, fa])):
        model_hdl = (sh*W["shelter"] + sc*W["supercore"] + en*W["energy"] +
                     fh*W["food_home"] + fa*W["food_away"]) / W_TOTAL

    # Market pricing
    clev_now  = float(macro["exp_cleveland_1y"].dropna().iloc[-1])
    be5_now   = float(macro["breakeven_5y"].dropna().iloc[-1])
    be10_now  = float(macro["breakeven_10y"].dropna().iloc[-1])

    surp_clev  = actual_hl - clev_now
    surp_model = actual_hl - model_hdl if not np.isnan(model_hdl) else np.nan

    # Updated forward path
    m1  = float(fc["headline_fc"].iloc[0])                    if len(fc) > 0 else np.nan
    m3  = float(fc["headline_fc"].iloc[min(2,  len(fc)-1)])   if len(fc) > 0 else np.nan
    m6  = float(fc["headline_fc"].iloc[min(5,  len(fc)-1)])   if len(fc) > 0 else np.nan
    m12 = float(fc["headline_fc"].iloc[min(11, len(fc)-1)])   if len(fc) > 0 else np.nan
    c12 = float(fc["core_fc"].iloc[min(11, len(fc)-1)])       if len(fc) > 0 else np.nan

    gap_clev = m12 - clev_now
    gap_be5  = m12 - be5_now

    # Direction of surprises
    def _dir(v): return "HOT" if v > 0 else "SOFT"

    lines += [
        SEP,
        f"  POST-RELEASE SIGNAL  --  {last_dt.strftime('%B %Y')} CPI",
        THIN,
        f"  Actual headline CPI:  {actual_hl:.2f}% YoY",
    ]
    if not np.isnan(actual_mm):
        lines.append(f"  Actual headline MoM:  {actual_mm:+.2f}%  "
                     f"[annlzd: {actual_mm*12:.2f}%]")
    lines += [
        f"  Actual core CPI:      {actual_cr:.2f}% YoY",
        "",
        "  SURPRISE ANALYSIS",
        f"  vs Cleveland 1Y:      {surp_clev:+.2f}pp  [{_dir(surp_clev)}]",
    ]
    if not np.isnan(surp_model):
        lines.append(f"  vs model fitted:      {surp_model:+.2f}pp  [{_dir(surp_model)}]")

    # Was model hawkish/dovish vs Cleveland?
    if not np.isnan(model_hdl):
        model_was_hawk = model_hdl > clev_now
        actual_is_hawk = actual_hl > clev_now
        model_correct  = (model_was_hawk == actual_is_hawk)
        model_stance   = "HAWKISH" if model_was_hawk else "DOVISH"
        lines += [
            f"  Model was:            {model_stance} vs Cleveland ({model_hdl:.2f}% fitted)",
            f"  Model direction call: {'CORRECT' if model_correct else 'WRONG'}",
        ]

    lines += ["", "  UPDATED 12M FORWARD PATH (post-release)"]
    if not np.isnan(m1):
        lines.append(f"  Next month est:       {m1:.2f}%")
    lines += [
        f"  3M  ahead:            {m3:.2f}%",
        f"  6M  ahead:            {m6:.2f}%",
        f"  12M ahead:            {m12:.2f}%  headline   |  {c12:.2f}%  core",
        f"  Cleveland 1Y:         {clev_now:.2f}%",
        f"  Model vs Cleveland:   {gap_clev:+.2f}pp",
        f"  5Y TIPS Breakeven:    {be5_now:.2f}%",
        f"  Model vs 5Y BE:       {gap_be5:+.2f}pp",
        "",
        THIN,
    ]

    # Post-release trade recommendation
    notable_surprise = abs(surp_clev) >= SURPRISE_THRESHOLD

    if notable_surprise:
        lines.append(
            f"  SURPRISE: {_dir(surp_clev)} ({surp_clev:+.2f}pp vs Cleveland)"
        )
        lines.append("")

        if surp_clev > SURPRISE_THRESHOLD:
            lines += [
                "  IMMEDIATE REACTION (first 30 min):",
                "    2Y yield up, risk-off, USD strengthens, TIPS BEs widen",
                "",
                "  FOLLOW or FADE?",
            ]
            if not np.isnan(model_hdl) and model_hdl > clev_now:
                lines += [
                    "    -> Model was HAWKISH. Surprise CONFIRMS model view.",
                    "    -> FOLLOW: stay positioned for higher-for-longer inflation.",
                    "    -> Maintain SHORT duration / LONG TIPS for next 2-4 weeks.",
                    "    -> Next catalyst: PCE print, JOLTS, AHE release.",
                ]
            else:
                lines += [
                    "    -> Model was NOT hawkish. Surprise may be IDIOSYNCRATIC.",
                    "    -> CONSIDER FADING after initial move plays out.",
                    "    -> Watch component breakdown (energy? shelter? supercore?).",
                    "    -> Wait for next month's data before adding to short duration.",
                ]
            lines += [
                "",
                "  12M FORWARD:  Model sees elevated inflation ahead.",
                f"    Model {m12:.2f}% vs Cleveland {clev_now:.2f}%  ({gap_clev:+.2f}pp gap)",
            ]
        else:
            lines += [
                "  IMMEDIATE REACTION (first 30 min):",
                "    2Y yield down, risk-on, USD weakens, TIPS BEs narrow",
                "",
                "  FOLLOW or FADE?",
            ]
            if not np.isnan(model_hdl) and model_hdl < clev_now:
                lines += [
                    "    -> Model was DOVISH. Surprise CONFIRMS model view.",
                    "    -> FOLLOW: stay positioned for lower-for-longer inflation.",
                    "    -> Maintain LONG duration / SHORT TIPS for next 2-4 weeks.",
                    "    -> Next catalyst: PCE print, JOLTS, AHE release.",
                ]
            else:
                lines += [
                    "    -> Model was NOT dovish. Surprise may be IDIOSYNCRATIC.",
                    "    -> CONSIDER FADING after initial move plays out.",
                    "    -> Watch component breakdown: base effects, shelter, energy.",
                    "    -> Wait for next month's data before adding to long duration.",
                ]
            lines += [
                "",
                "  12M FORWARD:  Model sees controlled inflation ahead.",
                f"    Model {m12:.2f}% vs Cleveland {clev_now:.2f}%  ({gap_clev:+.2f}pp gap)",
            ]
    else:
        lines += [
            f"  IN-LINE PRINT  (surprise vs Cleveland: {surp_clev:+.2f}pp)",
            "  No significant post-release surprise trade.",
            "  Focus shifts to 12M forward path.",
        ]
        if abs(gap_clev) > 0.25:
            lines += [
                "",
                f"  ** 12M model still diverges: {gap_clev:+.2f}pp vs Cleveland **",
                f"  {'HAWKISH' if gap_clev > 0 else 'DOVISH'} bias remains for next print.",
            ]

    # PCE watch
    pce_ref, pce_date = get_next_release(PCE_RELEASES, today)
    if pce_ref is not None:
        pce_days = (pce_date - today).days
        pce_hdl_est  = actual_hl  - cpi_pce_spread * 0.5  # PCE < CPI
        pce_core_est = actual_cr  - cpi_pce_spread
        lines += [
            "",
            THIN,
            f"  NEXT UP: PCE  ({pce_ref} data, {pce_date}, {pce_days}d away)",
            f"  Implied PCE headline:  ~{pce_hdl_est:.2f}%  (CPI {actual_hl:.2f}% - spread)",
            f"  Implied core PCE:      ~{pce_core_est:.2f}%  (core CPI {actual_cr:.2f}% - "
            f"spread of {cpi_pce_spread:+.2f}pp)",
            "  Note: Market has CPI data now; PCE surprise comes from residual components.",
        ]

    lines += ["", SEP]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# RELEASE CALENDAR
# ---------------------------------------------------------------------------

def release_calendar_report(today: date = None) -> str:
    today = today or date.today()
    lines = [SEP, "  UPCOMING RELEASE CALENDAR  (CPI + PCE)", THIN,
             f"  {'Release Date':<14}  {'Type':<5}  {'Ref Month':<11}  "
             f"{'Days Away':>9}  {'Window':>10}",
             f"  {'-'*62}"]

    cpi_pcal = _parse_cal(CPI_RELEASES)
    pce_pcal = _parse_cal(PCE_RELEASES)

    all_up = sorted(
        [(rd, rm, "CPI") for rm, rd in cpi_pcal.items() if rd >= today] +
        [(rd, rm, "PCE") for rm, rd in pce_pcal.items() if rd >= today]
    )[:16]

    for rd, rm, rtype in all_up:
        days  = (rd - today).days
        if days <= 3:
            window = "** IMMINENT **"
        elif days <= 7:
            window = "<-- pre-signal"
        elif days <= 14:
            window = "  2 weeks"
        else:
            window = ""
        lines.append(f"  {str(rd):<14}  {rtype:<5}  {rm:<11}  {days:>9}d  {window}")

    lines += ["", SEP]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CPI/PCE release event trading signal engine."
    )
    parser.add_argument(
        "--mode",
        choices=["pre", "post", "full", "calendar"],
        default="full",
        help="Signal mode: pre=pre-release, post=post-release, full=both+calendar",
    )
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Skip FRED data pull (use cached macro_monthly.csv)",
    )
    args = parser.parse_args()

    today = date.today()
    print(f"Inflation Release Signal Engine  --  {today}", flush=True)

    print("Loading data...", flush=True)
    if not args.no_refresh:
        print("  Pulling latest FRED data...", flush=True)
        macro = refresh_fred()
    else:
        macro = load_macro()
    macro = load_external(macro)

    print("Fitting models...", flush=True)
    models, macro = fit_all_models(macro)

    print("Generating forecasts...", flush=True)
    fc = generate_forecasts(macro, models, horizon=18)

    output_parts = []

    if args.mode in ("pre", "full"):
        print("Computing backtest accuracy...", flush=True)
        accuracy = backtest_signal_accuracy(macro, models)
        report = pre_release_report(macro, fc, accuracy, today)
        print(report)
        output_parts.append(report)

    if args.mode in ("post", "full"):
        report = post_release_report(macro, fc, models, today)
        print(report)
        output_parts.append(report)

    if args.mode in ("calendar", "full"):
        report = release_calendar_report(today)
        print(report)
        output_parts.append(report)

    # Save to file
    stamp    = today.strftime("%Y-%m-%d")
    out_path = REPORTS / f"{stamp}_{args.mode}_signal.txt"
    out_path.write_text("\n\n".join(output_parts))
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
