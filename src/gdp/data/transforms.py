"""
transforms.py — GDP Data Transforms
=====================================
QoQ SAAR, YoY, MoM, and monthly-to-quarterly bridging.
"""

import numpy as np
import pandas as pd


SKIP_TRANSFORM = {
    "consumer_confidence", "icsa", "breakeven_5y", "breakeven_10y",
    "fwd_5y5y", "credit_spread", "financial_conditions",
}

DERIVED_SUFFIXES = ("_yoy", "_mom", "_qoq", "_saar")


def compute_qoq_saar(quarterly_levels: pd.Series) -> pd.Series:
    """
    Compute quarter-on-quarter seasonally adjusted annualized rate.
    SAAR = ((level_t / level_{t-1})^4 - 1) * 100
    """
    qoq_ratio = quarterly_levels / quarterly_levels.shift(1)
    saar = (qoq_ratio ** 4 - 1) * 100
    return saar


def compute_yoy(levels: pd.Series) -> pd.Series:
    """12-month year-over-year percent change."""
    return levels.pct_change(12) * 100


def compute_mom(levels: pd.Series) -> pd.Series:
    """1-month month-over-month percent change."""
    return levels.pct_change(1) * 100


def bridge_monthly_to_quarterly(
    monthly: pd.Series,
    partial: bool = True,
) -> pd.Series:
    """
    Bridge monthly indicators to quarterly frequency by averaging
    within each quarter.
    """
    quarterly = monthly.resample("QS").mean()
    if not partial:
        counts = monthly.resample("QS").count()
        quarterly = quarterly[counts >= 3]
    return quarterly


def compute_all_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every level column in df, compute YoY and MoM transforms.
    Skips columns in SKIP_TRANSFORM and already-derived columns.
    """
    df = df.copy()
    level_cols = [
        c for c in df.columns
        if c not in SKIP_TRANSFORM
        and not any(c.endswith(s) for s in DERIVED_SUFFIXES)
    ]
    for col in level_cols:
        yoy_col = f"{col}_yoy"
        mom_col = f"{col}_mom"
        if yoy_col not in df.columns:
            df[yoy_col] = compute_yoy(df[col])
        if mom_col not in df.columns:
            df[mom_col] = compute_mom(df[col])
    return df
