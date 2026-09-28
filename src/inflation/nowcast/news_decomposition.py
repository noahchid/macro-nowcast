"""
news_decomposition.py — Nowcast Change Attribution
====================================================
Compares today's nowcast to yesterday's and attributes changes
to specific data releases and CPI items.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from inflation.nowcast.daily_engine import NowcastResult


from shared.paths import ROOT
@dataclass
class NewsItem:
    """Change attribution for a single CPI item."""
    item_key: str
    item_label: str
    weight: float
    yesterday_fc: float
    today_fc: float
    delta: float                     # today_fc - yesterday_fc
    contribution: float              # delta * weight / total_weight
    is_daily_updated: bool


@dataclass
class DataChange:
    """Raw data change for a single series."""
    series: str
    label: str
    yesterday_val: float
    today_val: float
    delta: float
    pct_change: float


@dataclass
class NewsDecomposition:
    """Full news decomposition for a daily nowcast update."""
    date: pd.Timestamp
    yesterday_headline: float
    today_headline: float
    headline_delta: float
    yesterday_core: float
    today_core: float
    core_delta: float
    items: list                      # list[NewsItem], sorted by abs(contribution)
    data_changes: list               # list[DataChange]
    is_first_run: bool = False


def compute_news(
    today_result: NowcastResult,
    yesterday_result: NowcastResult | None,
    item_configs: dict,
    daily_hf_today: pd.DataFrame,
    daily_hf_yesterday: pd.DataFrame = None,
) -> NewsDecomposition:
    """
    Compare today's nowcast to yesterday's and produce attribution.
    If yesterday_result is None (first run), report all items as new.
    """
    total_weight = sum(c.weight for c in item_configs.values())
    is_first = yesterday_result is None

    # A target rollover or feature-policy change is not economic news.
    if yesterday_result is not None and (
        getattr(today_result, 'target_month', None) != getattr(yesterday_result, 'target_month', None) or
        getattr(today_result, 'calendar_policy', 'legacy_positional') != getattr(yesterday_result, 'calendar_policy', 'legacy_positional')
    ):
        yesterday_result = None
        is_first = True

    # Item-level attribution
    items = []
    for key, cfg in item_configs.items():
        today_fc = today_result.item_nowcasts.get(key, np.nan)
        yesterday_fc = (
            yesterday_result.item_nowcasts.get(key, np.nan)
            if yesterday_result else np.nan
        )
        delta = today_fc - yesterday_fc if not (np.isnan(today_fc) or np.isnan(yesterday_fc)) else 0.0
        contribution = delta * cfg.weight / total_weight if total_weight > 0 else 0.0

        items.append(NewsItem(
            item_key=key,
            item_label=cfg.label,
            weight=cfg.weight,
            yesterday_fc=yesterday_fc,
            today_fc=today_fc,
            delta=delta,
            contribution=contribution,
            is_daily_updated=today_result.item_is_daily_updated.get(key, False),
        ))

    # Sort by absolute contribution (biggest movers first)
    items.sort(key=lambda x: abs(x.contribution), reverse=True)

    # Data-level changes
    data_changes = []
    if daily_hf_yesterday is not None and not daily_hf_today.empty:
        for col in daily_hf_today.columns:
            if col.endswith(("_yoy", "_mom", "_source_date")):
                continue

            today_val = _last_valid(daily_hf_today, col)
            yesterday_val = _last_valid(daily_hf_yesterday, col)

            if np.isnan(today_val) or np.isnan(yesterday_val):
                continue
            if today_val == yesterday_val:
                continue

            delta = today_val - yesterday_val
            pct = (delta / yesterday_val * 100) if yesterday_val != 0 else 0.0

            data_changes.append(DataChange(
                series=col,
                label=col.replace("_", " ").title(),
                yesterday_val=yesterday_val,
                today_val=today_val,
                delta=delta,
                pct_change=pct,
            ))

    data_changes.sort(key=lambda x: abs(x.pct_change), reverse=True)

    yesterday_hl = yesterday_result.headline if yesterday_result else np.nan
    yesterday_cr = yesterday_result.core if yesterday_result else np.nan

    return NewsDecomposition(
        date=today_result.date,
        yesterday_headline=yesterday_hl,
        today_headline=today_result.headline,
        headline_delta=today_result.headline - yesterday_hl if not np.isnan(yesterday_hl) else 0.0,
        yesterday_core=yesterday_cr,
        today_core=today_result.core,
        core_delta=today_result.core - yesterday_cr if not np.isnan(yesterday_cr) else 0.0,
        items=items,
        data_changes=data_changes,
        is_first_run=is_first,
    )


def _last_valid(df: pd.DataFrame, col: str) -> float:
    """Get last valid value for a column."""
    if col not in df.columns:
        return np.nan
    idx = df[col].last_valid_index()
    if idx is None:
        return np.nan
    return float(df.loc[idx, col])


def load_yesterday_nowcast(path: Path, before_date=None) -> NowcastResult | None:
    """Load yesterday's nowcast from inflation_daily_nowcast.csv."""
    if not path.exists():
        return None

    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.empty:
        return None
    if before_date is not None:
        df = df[df.index < pd.Timestamp(before_date).normalize()]
        if df.empty:
            return None

    row = df.iloc[-1]
    item_nowcasts = {}
    item_is_daily = {}

    for col in df.columns:
        if col.endswith("_fc"):
            key = col.replace("_fc", "")
            item_nowcasts[key] = float(row[col]) if not pd.isna(row[col]) else np.nan
        elif col.endswith("_daily"):
            key = col.replace("_daily", "")
            item_is_daily[key] = bool(row[col])

    return NowcastResult(
        calendar_policy=row.get("calendar_policy", "legacy_positional"),
        date=pd.Timestamp(row.name) if hasattr(row, "name") else pd.Timestamp(df.index[-1]),
        target_month=pd.Timestamp(row.get("target_month", pd.NaT)),
        item_nowcasts=item_nowcasts,
        headline=float(row.get("headline", np.nan)),
        core=float(row.get("core", np.nan)),
        group_subtotals={},
        data_freshness={},
        item_is_daily_updated=item_is_daily,
    )


def save_nowcast(result: NowcastResult, path: Path, history_path: Path, *, shadow_v2: "NowcastResult | None" = None):
    """Save today's nowcast to CSV (overwrite) and append to history.

    If shadow_v2 is provided, its headline/core/energy/used_vehicles are
    logged to *_v2 columns alongside the v1 outputs (silent shadow run).
    """
    from inflation.models.aggregator import CORE_DEFINITION
    import json
    row = {
        "asof": result.asof,
        "calendar_policy": result.calendar_policy,
        "target_mode": result.target_mode,
        "horizon": result.horizon,
        "last_observed_cpi_month": result.last_observed_cpi_month,
        "next_unpublished_month": result.next_unpublished_month,
        "feature_provenance": json.dumps(result.feature_provenance, sort_keys=True),
        "forecast_path": json.dumps(result.forecast_path, sort_keys=True),
        "core_definition": CORE_DEFINITION,
        "target_month": result.target_month,
        "headline": result.headline,
        "core": result.core,
    }
    # Prediction intervals
    if result.headline_lower is not None:
        row["headline_lower"] = result.headline_lower
        row["headline_upper"] = result.headline_upper
        row["core_lower"] = result.core_lower
        row["core_upper"] = result.core_upper
        row["confidence"] = result.confidence
    # Threshold probabilities
    for prob_key, prob_val in result.threshold_probs.items():
        row[prob_key] = prob_val
    for key, val in result.item_nowcasts.items():
        row[f"{key}_fc"] = val
    for key, val in result.item_is_daily_updated.items():
        row[f"{key}_daily"] = val

    if shadow_v2 is not None:
        row["headline_v2"] = shadow_v2.headline
        row["core_v2"] = shadow_v2.core
        row["energy_fc_v2"] = shadow_v2.item_nowcasts.get("energy", float("nan"))
        row["used_vehicles_fc_v2"] = shadow_v2.item_nowcasts.get(
            "used_vehicles", float("nan"))

    df = pd.DataFrame([row], index=[result.date])
    df.index.name = "date"

    # Overwrite current nowcast
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)

    # Append to history
    if history_path.exists():
        history = pd.read_csv(history_path, index_col=0, parse_dates=True)
        # Remove duplicate dates
        result_date = pd.Timestamp(result.date)
        history = history[history.index != result_date]
        history = pd.concat([history, df])
    else:
        history = df
    history = history[~history.index.duplicated(keep="last")].sort_index()
    history.to_csv(history_path)
