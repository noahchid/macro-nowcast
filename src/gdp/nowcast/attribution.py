"""Attribute the daily change in each bridge component to its causes.

Pure module: diffs today's vs yesterday's bridge-model state and splits each
component row's change into per-release amounts, revisions, the daily
markets & claims nudge, and model updates. Every row's lines sum exactly to
its total. Rendering lives elsewhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from gdp.nowcast.display_config import DisplayConfig

SCHEMA = 1
COEF_TOL = 1e-12
_DERIVED_SUFFIXES = ("_mom", "_yoy", "_qoq", "_saar")


@dataclass
class RowChange:
    total: float | None
    releases: dict[str, float] = field(default_factory=dict)
    release_months: dict[str, str] = field(default_factory=dict)
    revisions: float = 0.0
    markets: float = 0.0
    model_update: float = 0.0


@dataclass
class DayAttribution:
    status: str  # "ok" | "no_yesterday" | "new_quarter"
    rows: dict[str, RowChange] = field(default_factory=dict)
    new_series: list[str] = field(default_factory=list)
    new_quarter: str | None = None
    bridge_headline_change: float | None = None


def _clean(value):
    """Make a value JSON-able: NaN/inf -> None, numpy scalars -> python."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f if math.isfinite(f) else None


def _last_obs(df: pd.DataFrame | None, columns) -> dict[str, str]:
    out: dict[str, str] = {}
    if df is None:
        return out
    for col in columns:
        idx = df[col].last_valid_index()
        if idx is not None:
            out[str(col)] = pd.Timestamp(idx).strftime("%Y-%m-%d")
    return out


def build_attribution_state(
    result,
    component_configs: dict,
    display: DisplayConfig,
    monthly: pd.DataFrame,
    daily_hf: pd.DataFrame | None,
    date: str,
) -> dict:
    base_cols = [c for c in monthly.columns if not str(c).endswith(_DERIVED_SUFFIXES)]
    last_obs = _last_obs(monthly, base_cols)
    if daily_hf is not None:
        last_obs.update(_last_obs(daily_hf, list(daily_hf.columns)))
    return {
        "schema": SCHEMA,
        "date": str(date),
        "target_quarter": result.target_quarter,
        "bridge_headline": _clean(result.bridge_headline),
        "components": _clean(result.bridge_state),
        "series_last_obs": last_obs,
    }


def _quarter_label(target_quarter: str) -> str:
    year, _, q = str(target_quarter).partition("-")
    return f"{q} {year}" if q else str(target_quarter)


def _advanced_columns(today: dict, yesterday: dict) -> dict[str, str]:
    """Columns whose last observation date moved forward -> new last-obs date."""
    t_obs = today.get("series_last_obs") or {}
    y_obs = yesterday.get("series_last_obs") or {}
    return {c: d for c, d in t_obs.items() if c in y_obs and d > y_obs[c]}


def _attribute_component(
    key: str, t: dict, y: dict, weight: float, display: DisplayConfig, advanced: dict[str, str]
) -> RowChange:
    ft, fy = t.get("forecast"), y.get("forecast")
    if ft is None or fy is None:
        return RowChange(total=None)
    total = weight * (ft - fy)
    t_coef, y_coef = t.get("coefficients") or {}, y.get("coefficients") or {}
    changed = (
        t.get("model_kind") != y.get("model_kind")
        or set(t_coef) != set(y_coef)
        or any(abs(t_coef[k] - y_coef[k]) > COEF_TOL for k in t_coef if t_coef[k] is not None and y_coef[k] is not None)
        or any((t_coef[k] is None) != (y_coef[k] is None) for k in t_coef)
    )
    if changed:
        return RowChange(total=total, model_update=total)

    row = RowChange(total=total)
    months: dict[str, str] = {}
    t_feat, y_feat = t.get("features") or {}, y.get("features") or {}
    preds = t.get("feature_predictors") or {}
    for col, beta in t_coef.items():
        if col == "const":
            continue
        amt = weight * beta * (t_feat.get(col, 0.0) - y_feat.get(col, 0.0))
        pred = preds.get(col, "")
        src = None if str(pred).startswith("_ar") else display.predictors.get(pred)
        if src is not None and src.column in advanced:
            row.releases[src.release] = row.releases.get(src.release, 0.0) + amt
            month = advanced[src.column]
            if month > months.get(src.release, ""):
                months[src.release] = month
        else:
            row.revisions += amt
    row.release_months = {
        rel: pd.Timestamp(m).strftime("%b") for rel, m in months.items()
    }
    row.markets = weight * ((t.get("hf_adjustment") or 0.0) - (y.get("hf_adjustment") or 0.0))
    residual = total - (sum(row.releases.values()) + row.revisions + row.markets)
    row.revisions += residual
    return row


def attribute_day(
    today: dict, yesterday: dict | None, component_configs: dict, display: DisplayConfig
) -> DayAttribution:
    if not yesterday or yesterday.get("schema") != today.get("schema"):
        return DayAttribution(status="no_yesterday")
    if yesterday.get("target_quarter") != today.get("target_quarter"):
        return DayAttribution(
            status="new_quarter", new_quarter=_quarter_label(today.get("target_quarter", ""))
        )
    advanced = _advanced_columns(today, yesterday)
    t_comps, y_comps = today.get("components") or {}, yesterday.get("components") or {}
    rows: dict[str, RowChange] = {}
    for key, t in t_comps.items():
        cfg = component_configs.get(key)
        y = y_comps.get(key)
        if cfg is None or y is None:
            continue
        weight = 1.0 if cfg.is_contribution else cfg.weight
        rows[key] = _attribute_component(key, t, y, weight, display, advanced)
    th, yh = today.get("bridge_headline"), yesterday.get("bridge_headline")
    change = th - yh if th is not None and yh is not None else None
    return DayAttribution(
        status="ok", rows=rows, new_series=sorted(advanced), bridge_headline_change=change
    )
