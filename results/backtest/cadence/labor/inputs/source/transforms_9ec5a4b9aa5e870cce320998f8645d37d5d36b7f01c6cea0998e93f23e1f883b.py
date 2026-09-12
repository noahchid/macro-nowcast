# src/data/transforms.py
"""
transforms.py — Labor Market Data Transforms
==============================================
YoY, MoM, WoW, 4-week MA, and monthly aggregation from weekly data.
"""

import numpy as np
import pandas as pd


SKIP_TRANSFORM = {
    "consumer_confidence", "consumer_sentiment",
    "ism_employment", "ism_mfg_employment", "ism_svc_employment",
    "vix", "credit_spread", "yield_10y2y", "yield_10y3m",
    "nfci", "insured_urate",
}

DERIVED_SUFFIXES = ("_yoy", "_mom", "_wow", "_4wma", "_monthly_avg", "_diff")


def compute_yoy(levels: pd.Series) -> pd.Series:
    """12-month year-over-year percent change."""
    return levels.pct_change(12) * 100


def compute_mom(levels: pd.Series) -> pd.Series:
    """1-month month-over-month percent change."""
    return levels.pct_change(1) * 100


def compute_wow(levels: pd.Series) -> pd.Series:
    """1-week week-over-week percent change."""
    return levels.pct_change(1) * 100


def compute_4wk_ma(weekly_series: pd.Series) -> pd.Series:
    """4-week moving average of a weekly series."""
    return weekly_series.rolling(window=4).mean()


def compute_monthly_avg(weekly_series: pd.Series) -> pd.Series:
    """
    Average weekly observations within each calendar month.
    Handles partial months (uses whatever weeks are available).
    """
    return weekly_series.resample("MS").mean()


def compute_diff(levels: pd.Series) -> pd.Series:
    """First difference (for NFP: PAYEMS change in thousands)."""
    return levels.diff(1)


def compute_weekly_yoy(weekly_series: pd.Series) -> pd.Series:
    """52-week year-over-year percent change for weekly data."""
    return weekly_series.pct_change(52) * 100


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
    # 3-month rolling average of NFP (for post-hoc evaluation)
    if "nfp" in df.columns and "nfp_3m" not in df.columns:
        df["nfp_3m"] = df["nfp"].rolling(3).mean()
    return df
