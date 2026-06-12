"""
probability.py — Threshold Probability & Brier Score Tracking
==============================================================
Converts bootstrap forecast distributions into market-tradeable
probabilities (P(CPI > X%)) and scores them with Brier scores
after actuals are released.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Thresholds relevant to prediction markets (headline CPI YoY %)
DEFAULT_THRESHOLDS = [2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]


def compute_threshold_probs(
    samples: np.ndarray,
    thresholds: list[float] = None,
) -> dict[str, float]:
    """
    Compute P(CPI > threshold) for each threshold from bootstrap draws.

    Args:
        samples: array of n_boot forecast draws
        thresholds: list of CPI YoY % thresholds

    Returns:
        dict like {"prob_gt_2.00": 0.85, "prob_gt_2.50": 0.42, ...}
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    if samples is None or len(samples) == 0:
        return {_prob_key(t): np.nan for t in thresholds}

    n = len(samples)
    result = {}
    for t in thresholds:
        prob = float(np.sum(samples > t) / n)
        result[_prob_key(t)] = prob
    return result


def _prob_key(threshold: float) -> str:
    """Generate column key for a threshold probability."""
    return f"prob_gt_{threshold:.2f}"


def brier_score(prob: float, outcome: bool) -> float:
    """
    Brier score: (forecast_probability - outcome)^2
    Lower is better. Perfect = 0, worst = 1.
    """
    if np.isnan(prob):
        return np.nan
    return (prob - float(outcome)) ** 2


def score_forecast(
    probs: dict[str, float],
    actual: float,
    thresholds: list[float] = None,
) -> dict:
    """
    Compute Brier scores for all thresholds given actual CPI.

    Args:
        probs: dict from compute_threshold_probs()
        actual: realized CPI YoY %
        thresholds: same thresholds used to compute probs

    Returns:
        dict with per-threshold Brier scores + average
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    if np.isnan(actual):
        return {"avg_brier": np.nan}

    scores = {}
    valid_scores = []
    for t in thresholds:
        key = _prob_key(t)
        prob = probs.get(key, np.nan)
        outcome = actual > t
        bs = brier_score(prob, outcome)
        scores[f"{key}_brier"] = bs
        if not np.isnan(bs):
            valid_scores.append(bs)

    scores["avg_brier"] = float(np.mean(valid_scores)) if valid_scores else np.nan
    return scores


def score_history(
    history: pd.DataFrame,
    actuals: pd.DataFrame,
    thresholds: list[float] = None,
) -> pd.DataFrame:
    """
    Score historical probability forecasts against realized CPI.

    Joins daily_nowcast_history (which has prob_gt_* columns) with
    macro_monthly (which has actual cpi_yoy) by target_month.

    Takes the LAST forecast made for each target month (closest to
    the CPI release date) and scores it.

    Args:
        history: inflation_daily_nowcast_history.csv DataFrame (index=date)
        actuals: inflation_monthly.csv DataFrame with cpi_yoy column
        thresholds: thresholds to score

    Returns:
        DataFrame with one row per scored month, Brier scores per threshold
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    prob_cols = [_prob_key(t) for t in thresholds]

    # Check if probability columns exist in history
    available_cols = [c for c in prob_cols if c in history.columns]
    if not available_cols:
        return pd.DataFrame()

    # Get the last forecast for each target month
    if "target_month" not in history.columns:
        return pd.DataFrame()

    history = history.copy()
    history["target_month"] = pd.to_datetime(history["target_month"])
    last_per_month = history.groupby("target_month").last()

    # Join with actuals
    if "cpi_yoy" not in actuals.columns:
        return pd.DataFrame()

    rows = []
    for target_month, row in last_per_month.iterrows():
        if target_month not in actuals.index:
            continue
        actual = actuals.loc[target_month, "cpi_yoy"]
        if pd.isna(actual):
            continue

        probs = {col: row.get(col, np.nan) for col in prob_cols}
        scores = score_forecast(probs, actual, thresholds)

        result_row = {
            "target_month": target_month,
            "actual_headline": actual,
            "predicted_headline": row.get("headline", np.nan),
        }
        result_row.update(probs)
        result_row.update(scores)
        rows.append(result_row)

    return pd.DataFrame(rows)


def format_probability_table(
    probs: dict[str, float],
    thresholds: list[float] = None,
    label: str = "headline CPI YoY",
) -> list[str]:
    """Format probability table as text lines for reports."""
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    lines = [f"  PROBABILITY TABLE ({label})"]
    for t in thresholds:
        key = _prob_key(t)
        prob = probs.get(key, np.nan)
        if np.isnan(prob):
            prob_str = "  N/A"
        else:
            prob_str = f"{prob:>5.0%}"
        lines.append(f"  P(CPI > {t:.2f}%): {prob_str}")
    return lines


def format_probability_html(
    probs: dict[str, float],
    thresholds: list[float] = None,
    label: str = "Headline CPI YoY",
) -> str:
    """Format probability table as HTML for email reports."""
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    rows = ""
    for t in thresholds:
        key = _prob_key(t)
        prob = probs.get(key, np.nan)
        if np.isnan(prob):
            prob_str = "N/A"
            color = "#888"
        else:
            prob_str = f"{prob:.0%}"
            # Color: green for low prob (below target), red for high
            if prob > 0.7:
                color = "#c0392b"
            elif prob < 0.3:
                color = "#27ae60"
            else:
                color = "#333"

        rows += (
            f'<tr style="border-top:1px solid #eee">'
            f'<td style="padding:4px 8px 4px 0;font-size:13px;color:#555">'
            f'CPI &gt; {t:.2f}%</td>'
            f'<td style="text-align:right;padding:4px 0;font-size:13px;'
            f'font-weight:600;color:{color}">{prob_str}</td>'
            f'</tr>'
        )

    return (
        f'<table style="width:100%;border-collapse:collapse">'
        f'<thead><tr style="color:#888;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.05em">'
        f'<th style="text-align:left;padding-bottom:4px">Threshold</th>'
        f'<th style="text-align:right;padding-bottom:4px">Probability</th>'
        f'</tr></thead><tbody>{rows}</tbody></table>'
    )
