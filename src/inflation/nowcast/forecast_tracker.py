"""
forecast_tracker.py — Backward-Looking Forecast Recap
======================================================
Logs daily nowcasts and, on the first run after a CPI release,
compiles a recap showing how the forecast evolved and its final error.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


from shared.paths import ROOT
from inflation.data.calendar import CPI_RELEASES, release_at, eastern

RECAP_LOG = ROOT / "data" / "processed" / "forecast_recaps.csv"


@dataclass
class ItemAttribution:
    """Per-item attribution of forecast error to the headline error."""
    item_key: str
    item_label: str
    weight: float                # share of headline (normalized)
    forecast: float              # final item forecast (YoY %)
    actual: float                # published item actual (YoY %)
    error: float                 # forecast - actual (pp on that item)
    contribution: float          # error * weight (pp on headline)


@dataclass
class ForecastRecap:
    """Summary of forecast performance for one CPI release."""
    target_month: str
    release_date: str
    actual_headline: float
    actual_core: float
    final_forecast_headline: float
    final_forecast_core: float
    error_headline: float
    error_core: float
    first_forecast_headline: float
    first_forecast_core: float
    n_days_tracked: int
    daily_forecasts: pd.DataFrame  # date, headline, core columns
    calendar_policy: str = "legacy_positional"
    core_definition: str = "legacy_energy_only"
    convergence_headline: list = field(default_factory=list)  # weekly snapshots
    item_attribution: list = field(default_factory=list)  # list[ItemAttribution]


def get_just_released(today: pd.Timestamp, history_path: Path) -> str | None:
    """
    If today is the first run after a CPI release, return the ref month.
    "First run after" means: release_date < today, and we haven't already
    generated a recap for this month.
    """
    for ref_month, release_str in CPI_RELEASES.items():
        release_date = pd.Timestamp(release_str)
        if release_date >= today:
            continue
        days_since = (today - release_date).days
        if days_since > 5:
            continue

        if _recap_already_exists(ref_month):
            continue

        # Check history has forecasts for this target month
        if not history_path.exists():
            continue
        history = pd.read_csv(history_path, index_col=0, parse_dates=True)
        target_ts = pd.Timestamp(ref_month + "-01")
        mask = history["target_month"].apply(
            lambda x: pd.Timestamp(x) == target_ts if pd.notna(x) else False
        )
        if mask.sum() < 3:
            continue

        return ref_month

    return None


def _recap_already_exists(ref_month: str) -> bool:
    if not RECAP_LOG.exists():
        return False
    recaps = pd.read_csv(RECAP_LOG)
    return ref_month in recaps["target_month"].values


def fetch_actual_cpi(ref_month: str) -> tuple[float, float]:
    """Fetch actual headline and core CPI YoY for the reference month from FRED."""
    from fredapi import Fred
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        return np.nan, np.nan

    fred = Fred(api_key=api_key)
    ref_dt = pd.Timestamp(ref_month + "-01")

    headline = np.nan
    core = np.nan

    try:
        cpi = fred.get_series("CPIAUCSL", observation_start="2023-01-01")
        cpi = cpi.resample("MS").last().dropna()
        if ref_dt in cpi.index:
            base_dt = ref_dt - pd.DateOffset(months=12)
            if base_dt in cpi.index:
                headline = (cpi[ref_dt] / cpi[base_dt] - 1) * 100
    except Exception:
        pass

    try:
        core_cpi = fred.get_series("CPILFESL", observation_start="2023-01-01")
        core_cpi = core_cpi.resample("MS").last().dropna()
        if ref_dt in core_cpi.index:
            base_dt = ref_dt - pd.DateOffset(months=12)
            if base_dt in core_cpi.index:
                core = (core_cpi[ref_dt] / core_cpi[base_dt] - 1) * 100
    except Exception:
        pass

    return float(headline), float(core)


def fetch_actual_items(ref_month: str, item_configs: dict) -> dict:
    """
    Fetch actual YoY for each item from FRED for the reference month.
    Returns {item_key: yoy_pct}. Residual items are skipped (returned as NaN).
    """
    from fredapi import Fred
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        return {}

    fred = Fred(api_key=api_key)
    ref_dt = pd.Timestamp(ref_month + "-01")
    base_dt = ref_dt - pd.DateOffset(months=12)

    actuals = {}
    for key, cfg in item_configs.items():
        fred_id = getattr(cfg, "fred_id", None)
        if not fred_id or fred_id == "residual":
            actuals[key] = np.nan
            continue
        try:
            s = fred.get_series(fred_id, observation_start="2023-01-01")
            s = s.resample("MS").last().dropna()
            if ref_dt in s.index and base_dt in s.index:
                actuals[key] = float((s[ref_dt] / s[base_dt] - 1) * 100)
            else:
                actuals[key] = np.nan
        except Exception:
            actuals[key] = np.nan

    return actuals


def _compute_item_attribution(
    final_forecasts: dict,
    actuals: dict,
    item_configs: dict,
) -> list:
    """Build per-item ItemAttribution sorted by |contribution| descending."""
    total_weight = sum(c.weight for c in item_configs.values())
    if total_weight == 0:
        return []

    attribs = []
    for key, cfg in item_configs.items():
        fc = final_forecasts.get(key, np.nan)
        actual = actuals.get(key, np.nan)
        if np.isnan(fc) or np.isnan(actual):
            continue
        error = fc - actual
        weight_norm = cfg.weight / total_weight
        contribution = error * weight_norm
        attribs.append(ItemAttribution(
            item_key=key,
            item_label=cfg.label,
            weight=weight_norm,
            forecast=fc,
            actual=actual,
            error=error,
            contribution=contribution,
        ))

    attribs.sort(key=lambda x: abs(x.contribution), reverse=True)
    return attribs


def generate_recap(
    ref_month: str,
    history_path: Path,
    actual_headline: float = None,
    actual_core: float = None,
    item_configs: dict = None,
) -> ForecastRecap | None:
    """Build a ForecastRecap for a given target month from the history log."""
    if not history_path.exists():
        return None

    history = pd.read_csv(history_path, index_col=0, parse_dates=True)
    target_ts = pd.Timestamp(ref_month + "-01")

    mask = history["target_month"].apply(
        lambda x: pd.Timestamp(x) == target_ts if pd.notna(x) else False
    )
    month_history = history[mask].sort_index()
    publication = release_at(target_ts)
    if publication is not None:
        # Explicit asof wins. Legacy day-only rows have unknown intraday timing;
        # exclude release-day rows unless their timestamp proves pre-release.
        allowed = []
        for day, row in month_history.iterrows():
            stamp = row.get('asof')
            allowed.append(eastern(stamp) < publication if pd.notna(stamp)
                           else eastern(day).normalize() < publication.normalize())
        month_history = month_history.loc[allowed]

    if len(month_history) < 3:
        return None

    if actual_headline is None or np.isnan(actual_headline):
        actual_headline, actual_core = fetch_actual_cpi(ref_month)

    if np.isnan(actual_headline):
        return None

    daily_fc = month_history[["headline", "core"]].copy()
    daily_fc.columns = ["headline", "core"]

    first_hl = float(daily_fc["headline"].iloc[0])
    first_cr = float(daily_fc["core"].iloc[0])
    final_hl = float(daily_fc["headline"].iloc[-1])
    final_cr = float(daily_fc["core"].iloc[-1])

    # Weekly snapshots for convergence view
    weekly = daily_fc.resample("W-FRI").last().dropna()
    convergence = [
        {"date": d.strftime("%Y-%m-%d"), "headline": float(r["headline"]), "core": float(r["core"])}
        for d, r in weekly.iterrows()
    ]

    # Item-level attribution (if item configs available)
    attribution = []
    final_row = month_history.iloc[-1]
    final_item_forecasts = {
        col[:-3]: float(final_row[col]) if pd.notna(final_row[col]) else np.nan
        for col in month_history.columns if col.endswith("_fc") and col not in ("headline_fc", "core_fc")
    }
    if item_configs and final_item_forecasts:
        actuals = fetch_actual_items(ref_month, item_configs)
        attribution = _compute_item_attribution(
            final_item_forecasts, actuals, item_configs
        )

    recap = ForecastRecap(
        target_month=ref_month,
        release_date=CPI_RELEASES.get(ref_month, ""),
        actual_headline=actual_headline,
        actual_core=actual_core,
        final_forecast_headline=final_hl,
        final_forecast_core=final_cr,
        error_headline=final_hl - actual_headline,
        error_core=final_cr - actual_core,
        first_forecast_headline=first_hl,
        first_forecast_core=first_cr,
        n_days_tracked=len(daily_fc),
        daily_forecasts=daily_fc,
        convergence_headline=convergence,
        item_attribution=attribution,
    )

    recap.calendar_policy = str(month_history.iloc[-1].get("calendar_policy", "legacy_positional"))
    recap.core_definition = str(month_history.iloc[-1].get("core_definition", "legacy_energy_only"))
    _save_recap(recap)
    return recap


def _save_recap(recap: ForecastRecap):
    """Append recap summary to the persistent log."""
    row = {
        "calendar_policy": recap.calendar_policy,
        "core_definition": recap.core_definition,
        "target_month": recap.target_month,
        "release_date": recap.release_date,
        "actual_headline": recap.actual_headline,
        "actual_core": recap.actual_core,
        "final_fc_headline": recap.final_forecast_headline,
        "final_fc_core": recap.final_forecast_core,
        "error_headline": recap.error_headline,
        "error_core": recap.error_core,
        "first_fc_headline": recap.first_forecast_headline,
        "first_fc_core": recap.first_forecast_core,
        "n_days": recap.n_days_tracked,
    }
    df = pd.DataFrame([row])

    if RECAP_LOG.exists():
        existing = pd.read_csv(RECAP_LOG)
        existing = existing[existing["target_month"] != recap.target_month]
        df = pd.concat([existing, df], ignore_index=True)

    RECAP_LOG.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RECAP_LOG, index=False)

    _append_oos_errors(recap)


def _append_oos_errors(recap: ForecastRecap):
    """
    Append the realized errors to the persisted OOS error store
    (data/processed/oos_errors.csv) so the calibrator picks them up without
    waiting for the next walk-forward regeneration. Error convention matches
    the calibration module: e = actual - forecast.
    """
    store_path = ROOT / "data" / "processed" / "oos_errors.csv"
    if not store_path.exists():
        return
    try:
        store = pd.read_csv(store_path, parse_dates=["date"])
        target = pd.Timestamp(recap.target_month + "-01")
        rows = []
        for series, actual, fc in (
            ("headline", recap.actual_headline, recap.final_forecast_headline),
            ("core", recap.actual_core, recap.final_forecast_core),
        ):
            from inflation.models.aggregator import CORE_DEFINITION
            if series == "core" and recap.core_definition != CORE_DEFINITION:
                continue
            if np.isnan(actual) or np.isnan(fc):
                continue
            rows.append({"series": series, "date": target,
                         "core_definition": recap.core_definition if series == "core" else None,
                         "horizon": 1, "error": actual - fc})
        if rows:
            store = (pd.concat([store, pd.DataFrame(rows)], ignore_index=True)
                     .drop_duplicates(subset=["series", "date", "horizon"],
                                      keep="first")
                     .sort_values(["series", "date"]))
            store.to_csv(store_path, index=False)
    except Exception:
        pass  # never let bookkeeping break the recap
