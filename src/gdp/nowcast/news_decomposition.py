"""
news_decomposition.py — Nowcast Change Attribution
====================================================
Attributes daily nowcast changes to specific GDP components
and their underlying data releases.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class NewsItem:
    component: str
    label: str
    change: float         # change in component forecast (pp)
    contribution: float   # weighted contribution to headline change (pp)
    driver: str           # which data release caused the change


def compute_news_items(
    today_forecasts: dict,
    yesterday_forecasts: dict,
    weights: dict,
    threshold: float = 0.005,
) -> list:
    """
    Compare today's vs yesterday's component forecasts.
    Returns list of NewsItems for components that changed.
    """
    news = []
    for key, today_val in today_forecasts.items():
        yesterday_val = yesterday_forecasts.get(key)
        if yesterday_val is None:
            continue
        change = today_val - yesterday_val
        if abs(change) < threshold:
            continue
        weight = weights.get(key, 0.0)
        news.append(NewsItem(
            component=key,
            label=key.replace("_", " ").title(),
            change=round(change, 4),
            contribution=round(weight * change, 4),
            driver="data update",
        ))
    # Sort by absolute contribution
    news.sort(key=lambda n: abs(n.contribution), reverse=True)
    return news


def format_news(news: list, headline_change: float) -> str:
    """Format news decomposition for text report."""
    if not news:
        return "News Decomposition:\n  No changes — all components unchanged"

    lines = [f"News Decomposition (headline change: {headline_change:+.2f}pp):"]
    for item in news:
        arrow = "+" if item.change > 0 else ""
        lines.append(
            f"  {item.label:30s} {arrow}{item.change:.2f}pp  "
            f"({arrow}{item.contribution:.2f}pp to headline)  [{item.driver}]"
        )
    return "\n".join(lines)


def save_nowcast(
    component_forecasts: dict[str, float],
    headline: float,
    date: str,
    path: Path,
    history_path: Path = None,
) -> None:
    """Save current nowcast to CSV and append to history."""
    row = {"date": date, "headline": headline}
    row.update(component_forecasts)
    df = pd.DataFrame([row])

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    if history_path:
        if history_path.exists():
            history = pd.read_csv(history_path)
            history = pd.concat([history, df], ignore_index=True)
        else:
            history = df
        # Idempotent daily state: a manual rerun replaces today's row rather
        # than creating another "yesterday" candidate for the same date.
        history = (
            history.drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
        history.to_csv(history_path, index=False)


def load_yesterday_nowcast(history_path: Path, before_date=None) -> Optional[dict]:
    """Load the most recent nowcast from history."""
    if not history_path.exists():
        return None
    df = pd.read_csv(history_path)
    if df.empty:
        return None
    if before_date is not None:
        dates = pd.to_datetime(df["date"], errors="coerce")
        df = df[dates < pd.Timestamp(before_date).normalize()]
        if df.empty:
            return None
    row = df.iloc[-1]
    return row.to_dict()
