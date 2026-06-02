"""
regime_signal.py — Labor Market Regime Indicators
====================================================
Computes trend, momentum, and deterioration signals from labor data.
No models — just data transformations and calibrated thresholds.

The model infrastructure (claims_model.py, bridge_model.py) is preserved
for future experimentation, but the daily output uses these indicators.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class LaborRegimeSignal:
    """Daily labor market regime assessment."""
    date: str

    # --- Claims ---
    claims_latest: float                # Last weekly print
    claims_4wma: float                  # 4-week moving average
    claims_13wma: float                 # 13-week (quarterly) moving average
    claims_trend: str                   # "rising" | "falling" | "flat"
    claims_3m_change_pct: float         # % change in 4wMA over 13 weeks
    claims_yoy_pct: float              # YoY % change

    # --- Unemployment ---
    unemployment_current: float         # Latest BLS print
    sahm_indicator: float               # 3m MA minus 12m low
    sahm_threshold_distance: float      # Distance to 0.5pp trigger
    unemployment_trend: str             # "rising" | "falling" | "flat"

    # --- Payrolls ---
    nfp_latest: float                   # Last month's print
    nfp_3m_avg: float                   # 3-month average
    nfp_12m_avg: float                  # 12-month average (best naive forecast)
    nfp_trend: str                      # "accelerating" | "decelerating" | "stable"
    nfp_breadth: float                  # How far recent prints are from 12m avg

    # --- Composite ---
    regime: str                         # "expansion" | "softening" | "deteriorating" | "recession_warning"
    regime_score: float                 # 0 (strong expansion) to 1 (recession warning)
    flags: list = field(default_factory=list)  # Human-readable warning flags


def compute_trend(series: pd.Series, short_window: int, long_window: int,
                  threshold_pct: float = 5.0) -> str:
    """Classify trend based on short vs long moving average."""
    short_ma = series.rolling(short_window).mean().iloc[-1]
    long_ma = series.rolling(long_window).mean().iloc[-1]
    pct_diff = (short_ma / long_ma - 1) * 100 if long_ma != 0 else 0
    if pct_diff > threshold_pct:
        return "rising"
    elif pct_diff < -threshold_pct:
        return "falling"
    return "flat"


def compute_nfp_trend(nfp: pd.Series) -> str:
    """Classify NFP trend: accelerating, decelerating, or stable."""
    if len(nfp) < 12:
        return "stable"
    avg_3m = nfp.iloc[-3:].mean()
    avg_12m = nfp.iloc[-12:].mean()
    if avg_12m == 0:
        return "stable"
    ratio = avg_3m / avg_12m
    if ratio > 1.2:
        return "accelerating"
    elif ratio < 0.8:
        return "decelerating"
    return "stable"


def compute_sahm_indicator(unemployment: pd.Series) -> tuple[float, float]:
    """
    Sahm Rule: 3-month MA of unemployment minus 12-month low.
    Returns (indicator_value, distance_to_0.5_threshold).
    """
    if len(unemployment) < 12:
        return 0.0, 0.5
    ma_3m = unemployment.iloc[-3:].mean()
    low_12m = unemployment.iloc[-12:].min()
    indicator = ma_3m - low_12m
    distance = 0.5 - indicator
    return round(indicator, 3), round(distance, 3)


def compute_regime_score(
    claims_3m_change_pct: float,
    sahm_indicator: float,
    nfp_trend: str,
    nfp_3m_avg: float,
) -> tuple[float, str, list]:
    """
    Composite regime score from 0 (strong expansion) to 1 (recession warning).
    Returns (score, regime_label, warning_flags).
    """
    score = 0.0
    flags = []

    # Claims trend component (0 to 0.3)
    if claims_3m_change_pct > 20:
        score += 0.3
        flags.append(f"Claims surging: +{claims_3m_change_pct:.0f}% over 3 months")
    elif claims_3m_change_pct > 10:
        score += 0.2
        flags.append(f"Claims rising: +{claims_3m_change_pct:.0f}% over 3 months")
    elif claims_3m_change_pct > 5:
        score += 0.1

    # Sahm indicator component (0 to 0.4)
    if sahm_indicator >= 0.5:
        score += 0.4
        flags.append(f"Sahm rule triggered: {sahm_indicator:.2f}pp (>=0.50)")
    elif sahm_indicator >= 0.3:
        score += 0.25
        flags.append(f"Sahm rule near trigger: {sahm_indicator:.2f}pp")
    elif sahm_indicator >= 0.2:
        score += 0.1

    # NFP component (0 to 0.3)
    if nfp_3m_avg < 0:
        score += 0.3
        flags.append(f"Economy losing jobs: 3m avg = {nfp_3m_avg:+,.0f}K")
    elif nfp_3m_avg < 50:
        score += 0.2
        flags.append(f"Job growth near stall: 3m avg = {nfp_3m_avg:+,.0f}K")
    elif nfp_3m_avg < 100:
        score += 0.1

    if nfp_trend == "decelerating":
        score += 0.05
        flags.append("Payroll growth decelerating")

    score = min(score, 1.0)

    if score >= 0.7:
        regime = "recession_warning"
    elif score >= 0.4:
        regime = "deteriorating"
    elif score >= 0.2:
        regime = "softening"
    else:
        regime = "expansion"

    return score, regime, flags


def compute_labor_regime(
    weekly_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    today: pd.Timestamp,
) -> LaborRegimeSignal:
    """
    Compute the full labor regime signal from latest data.

    Args:
        weekly_df: Weekly claims data with 'icsa' column (and transforms)
        monthly_df: Monthly macro data with 'unemployment', 'nfp' columns
        today: Current date
    """
    # --- Claims ---
    icsa = weekly_df["icsa"].dropna() if "icsa" in weekly_df.columns else pd.Series(dtype=float)

    claims_latest = float(icsa.iloc[-1]) if len(icsa) > 0 else np.nan
    claims_4wma = float(icsa.rolling(4).mean().iloc[-1]) if len(icsa) >= 4 else np.nan
    claims_13wma = float(icsa.rolling(13).mean().iloc[-1]) if len(icsa) >= 13 else np.nan

    claims_trend = "flat"
    claims_3m_change_pct = 0.0
    if len(icsa) >= 13:
        claims_trend = compute_trend(icsa, short_window=4, long_window=13)
        ma_now = icsa.rolling(4).mean().iloc[-1]
        ma_13w_ago = icsa.rolling(4).mean().iloc[-13] if len(icsa) >= 17 else ma_now
        claims_3m_change_pct = round((ma_now / ma_13w_ago - 1) * 100, 1) if ma_13w_ago != 0 else 0.0

    claims_yoy_pct = 0.0
    if len(icsa) >= 52:
        claims_yoy_pct = round((icsa.iloc[-1] / icsa.iloc[-52] - 1) * 100, 1)

    # --- Unemployment ---
    unemp = monthly_df["unemployment"].dropna() if "unemployment" in monthly_df.columns else pd.Series(dtype=float)
    unemployment_current = float(unemp.iloc[-1]) if len(unemp) > 0 else np.nan

    sahm_val, sahm_dist = compute_sahm_indicator(unemp)

    unemp_trend = "flat"
    if len(unemp) >= 6:
        recent_3m = unemp.iloc[-3:].mean()
        prior_3m = unemp.iloc[-6:-3].mean()
        diff = recent_3m - prior_3m
        if diff > 0.15:
            unemp_trend = "rising"
        elif diff < -0.15:
            unemp_trend = "falling"

    # --- NFP ---
    nfp = monthly_df["nfp"].dropna() if "nfp" in monthly_df.columns else pd.Series(dtype=float)
    nfp_latest = float(nfp.iloc[-1]) if len(nfp) > 0 else np.nan
    nfp_3m_avg = float(nfp.iloc[-3:].mean()) if len(nfp) >= 3 else np.nan
    nfp_12m_avg = float(nfp.iloc[-12:].mean()) if len(nfp) >= 12 else np.nan
    nfp_trend_label = compute_nfp_trend(nfp)
    nfp_breadth = round(nfp_latest - nfp_12m_avg, 1) if not np.isnan(nfp_latest) and not np.isnan(nfp_12m_avg) else 0.0

    # --- Composite ---
    score, regime, flags = compute_regime_score(
        claims_3m_change_pct, sahm_val, nfp_trend_label,
        nfp_3m_avg if not np.isnan(nfp_3m_avg) else 0.0,
    )

    return LaborRegimeSignal(
        date=today.strftime("%Y-%m-%d"),
        claims_latest=claims_latest,
        claims_4wma=claims_4wma,
        claims_13wma=claims_13wma,
        claims_trend=claims_trend,
        claims_3m_change_pct=claims_3m_change_pct,
        claims_yoy_pct=claims_yoy_pct,
        unemployment_current=unemployment_current,
        sahm_indicator=sahm_val,
        sahm_threshold_distance=sahm_dist,
        unemployment_trend=unemp_trend,
        nfp_latest=nfp_latest,
        nfp_3m_avg=nfp_3m_avg,
        nfp_12m_avg=nfp_12m_avg,
        nfp_trend=nfp_trend_label,
        nfp_breadth=nfp_breadth,
        regime=regime,
        regime_score=score,
        flags=flags,
    )
