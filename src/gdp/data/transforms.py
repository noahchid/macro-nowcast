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
    from gdp.data.source_contracts import canonicalize_columns
    df = canonicalize_columns(df)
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


def build_bridge_quarterly(monthly: pd.DataFrame) -> pd.DataFrame:
    """Quarterly bridge inputs from the caller's release-available monthly panel.

    Ordinary averages remain unchanged. New release-based proxies are differences
    in dollar levels (trade), acceleration in observed inventory stocks, and real
    PCE growth. An incomplete quarter uses available months only: the last stock
    reading is a flat-completion estimate, never a claimed observed quarter-end.
    No forward/backward filling crosses a missing quarter.
    """
    from gdp.data.source_contracts import canonicalize_columns
    monthly = canonicalize_columns(monthly)
    quarter = monthly.resample('QS').mean()
    if 'trade_balance' in monthly:
        balance = monthly['trade_balance'].replace([np.inf, -np.inf], np.nan).resample('QS').mean()
        quarter['trade_balance_change'] = balance.diff() / 1000.0
    stocks = ['wholesale_inventories', 'retail_inventories']
    if all(column in monthly for column in stocks):
        # Require both stocks from the same reference month; don't add a newer
        # retail reading to an older wholesale reading and call it an observation.
        combined = monthly[stocks].replace([np.inf, -np.inf], np.nan).sum(axis=1, min_count=2)
        ending = combined.resample('QS').last()
        quarter['distribution_inventory_acceleration'] = ending.diff().diff() / 1000.0
    if 'real_pce_monthly' in monthly:
        levels = monthly.real_pce_monthly.replace([np.inf, -np.inf], np.nan).resample('QS').mean()
        positive = (levels > 0) & (levels.shift(1) > 0)
        quarter['real_pce_qoq_saar'] = (((levels / levels.shift(1)) ** 4 - 1) * 100).where(positive)
    return quarter


def merge_bridge_inputs(monthly: pd.DataFrame, quarterly: pd.DataFrame) -> pd.DataFrame:
    """Keep released monthly predictors even before their quarter's GDP is known.

    Outcomes remain missing for unfinished/unpublished quarters. This panel is
    bridge-only: factor models continue to consume the original monthly panel.
    """
    return build_bridge_quarterly(monthly).join(quarterly, how="left")


def bridge_release_audit(monthly: pd.DataFrame, target_quarter) -> dict:
    """Describe monthly evidence underlying partial-quarter release proxies."""
    start = pd.Timestamp(target_quarter).to_period('Q').start_time
    end = start + pd.offsets.QuarterEnd()
    current = monthly.loc[start:end]
    out = {}
    for feature, columns in {
        'trade_balance_change': ['trade_balance'],
        'distribution_inventory_acceleration': ['wholesale_inventories', 'retail_inventories'],
        'real_pce_qoq_saar': ['real_pce_monthly'],
    }.items():
        if not all(c in current for c in columns):
            out[feature] = {'observed_months': 0, 'last_reference_month': None, 'status': 'missing_source'}
            continue
        known = current[columns].replace([np.inf, -np.inf], np.nan).dropna()
        count = len(known)
        out[feature] = {'observed_months': count,
                        'last_reference_month': str(known.index[-1].to_period('M')) if count else None,
                        'status': 'complete_quarter' if count == 3 else 'partial_quarter_proxy' if count else 'missing_source'}
    return out
