"""news_decomposition.py — Nowcast Change Attribution"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pandas as pd

@dataclass
class NewsItem:
    target: str
    label: str
    change: float
    driver: str

def compute_news_items(today_forecasts: dict, yesterday_forecasts: dict, threshold: float = 0.005) -> list:
    news = []
    for key, today_val in today_forecasts.items():
        yesterday_val = yesterday_forecasts.get(key)
        if yesterday_val is None:
            continue
        change = today_val - yesterday_val
        if abs(change) < threshold:
            continue
        news.append(NewsItem(target=key, label=key.replace("_", " ").title(), change=round(change, 4), driver="data update"))
    news.sort(key=lambda n: abs(n.change), reverse=True)
    return news

def format_news(news: list, target_label: str) -> str:
    if not news:
        return f"  {target_label} News: unchanged"
    lines = [f"  {target_label} News:"]
    for item in news:
        arrow = "+" if item.change > 0 else ""
        lines.append(f"    {item.label:25s} {arrow}{item.change:.4f}  [{item.driver}]")
    return "\n".join(lines)

def save_nowcast(forecasts: dict[str, float], date: str, path: Path, history_path: Path = None) -> None:
    row = {"date": date}
    row.update(forecasts)
    df = pd.DataFrame([row])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if history_path:
        if history_path.exists():
            history = pd.read_csv(history_path)
            history = pd.concat([history, df], ignore_index=True)
        else:
            history = df
        # A scheduled run and a workflow_dispatch can occur on the same day.
        # Keep one canonical row per date so history remains idempotent.
        history = (
            history.drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
        history.to_csv(history_path, index=False)

def load_yesterday_nowcast(history_path: Path, before_date=None) -> Optional[dict]:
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
    return df.iloc[-1].to_dict()
