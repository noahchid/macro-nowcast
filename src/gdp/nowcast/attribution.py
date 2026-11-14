"""Attribute the daily change in each bridge component to its causes.

Pure module: diffs today's vs yesterday's bridge-model state and splits each
component row's change into per-release amounts, revisions, the daily
markets & claims nudge, and model updates. Every row's lines sum exactly to
its total. Rendering lives elsewhere.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field

import pandas as pd
from pathlib import Path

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
    # Daily HF series live in their own namespace so a daily column that shares
    # a name with a monthly one (usd_broad) never moves the monthly last-obs.
    daily_obs = _last_obs(daily_hf, list(daily_hf.columns)) if daily_hf is not None else {}
    return {
        "schema": SCHEMA,
        "date": str(date),
        "target_quarter": result.target_quarter,
        "bridge_headline": _clean(result.bridge_headline),
        "components": _clean(result.bridge_state),
        "series_last_obs": last_obs,
        "daily_last_obs": daily_obs,
    }


def _quarter_label(target_quarter: str) -> str:
    year, _, q = str(target_quarter).partition("-")
    return f"{q} {year}" if q else str(target_quarter)


def _advanced_columns(today: dict, yesterday: dict, key: str = "series_last_obs") -> dict[str, str]:
    """Columns whose last observation date moved forward -> new last-obs date."""
    t_obs = today.get(key) or {}
    y_obs = yesterday.get(key) or {}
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
    daily_advanced = _advanced_columns(today, yesterday, "daily_last_obs")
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
        status="ok", rows=rows, new_series=sorted(set(advanced) | set(daily_advanced)), bridge_headline_change=change
    )


def safe_attribute_day(
    today: dict, yesterday: dict | None, component_configs: dict, display: DisplayConfig
) -> tuple[DayAttribution, str | None]:
    """attribute_day that degrades to the no_yesterday path on a corrupt entry.

    Returns (attribution, warning); warning is None when nothing went wrong.
    """
    try:
        return attribute_day(today, yesterday, component_configs, display), None
    except Exception as e:
        return (
            DayAttribution(status="no_yesterday"),
            f"GDP attribution: yesterday's state unusable ({type(e).__name__}: {e}); no comparison",
        )


# ---------------------------------------------------------------------------
# Components view: display-ready dict for the email section
# ---------------------------------------------------------------------------

HIDE_BELOW = 0.005
_MINUS = "−"


def _shown(x) -> float | None:
    """Apply the hide rule: None for missing or |x| < 0.005."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x) or abs(x) < HIDE_BELOW:
        return None
    return x


def _signed(text_abs: str, value: float, plus: bool = True) -> str:
    if value < 0:
        return _MINUS + text_abs
    return ("+" if plus else "") + text_abs


def _humanize(column: str) -> str:
    text = str(column).replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _indicator_text(ind, monthly: pd.DataFrame | None) -> str | None:
    if monthly is None:
        return None
    col = f"{ind.column}_mom" if ind.fmt == "pct_mom" else ind.column
    if col not in monthly.columns:
        return None
    series = monthly[col].dropna()
    if series.empty:
        return None
    last = float(series.iloc[-1])
    month = pd.Timestamp(series.index[-1]).strftime("%b")
    if ind.fmt == "pct_mom":
        reading = _signed(f"{abs(last):.1f}%", last) + " m/m"
    elif ind.fmt == "diff_k":
        if len(series) < 2:
            return None
        d = last - float(series.iloc[-2])
        reading = _signed(f"{abs(d):,.0f}K", d)
    elif ind.fmt == "level_m":
        reading = f"{last / 1000:.2f}M"
    elif ind.fmt == "usd_b":
        b = last / 1000
        reading = (_MINUS if b < 0 else "") + f"${abs(b):.1f}B"
    else:
        return None
    return f"{ind.label} {reading} ({month})"


def build_components_view(
    result,
    component_configs: dict,
    display: DisplayConfig,
    monthly: pd.DataFrame | None,
    attribution: DayAttribution,
    headline_change: float | None,
    daily_hf_mapped: set[str],
) -> dict:
    """Turn the nowcast result + day attribution into a renderer-ready dict.

    All arithmetic, sorting, hiding and labelling happens here; floats stay
    unrounded except where the hide rule turns them into None.
    """
    rows: list[dict] = []
    na_rows: list[str] = []
    for key, fc in result.component_forecasts.items():
        cfg = component_configs.get(key)
        rd = display.rows.get(key)
        label = rd.label if rd else (cfg.label if cfg else key)
        contribution = None
        if cfg is not None and fc is not None and math.isfinite(float(fc)):
            contribution = float(fc) if cfg.is_contribution else cfg.weight * float(fc)
        if contribution is None:
            na_rows.append(label)
        kind = ((result.bridge_state or {}).get(key) or {}).get("model_kind") or "main"
        text = _indicator_text(rd.indicator(kind), monthly) if rd else None
        rc = attribution.rows.get(key)
        releases, change, tinted = [], None, False
        revisions = markets = model_update = None
        if rc is not None:
            change = rc.total
            for name, amt in rc.releases.items():
                if _shown(amt) is not None:
                    releases.append(
                        {"name": name, "month": rc.release_months.get(name, ""), "amount": float(amt)}
                    )
            releases.sort(key=lambda r: -abs(r["amount"]))
            tinted = bool(releases)
            revisions, markets, model_update = _shown(rc.revisions), _shown(rc.markets), _shown(rc.model_update)
        rows.append(
            {
                "key": key, "label": label, "contribution": contribution,
                "indicator_text": text, "change": change, "tinted": tinted,
                "releases": releases, "revisions": revisions,
                "markets": markets, "model_update": model_update,
            }
        )
    rows.sort(key=lambda r: (r["contribution"] is None, -(r["contribution"] or 0.0)))

    bridge_total = float(result.bridge_headline)
    components_sum = sum(r["contribution"] for r in rows if r["contribution"] is not None)

    today = None
    if attribution.status == "ok":
        # Footer totals come from the raw per-row values across ALL rows; the
        # hide rule is applied once, here, so shown terms add up to the total
        # to within display rounding.
        raw = list(attribution.rows.values())
        sum_totals = float(sum(rc.total for rc in raw if rc.total is not None))
        bhc = attribution.bridge_headline_change
        agg = 0.0 if bhc is None else float(bhc) - sum_totals
        rel_sum: dict[str, float] = {}
        rel_rows: dict[str, int] = {}
        for rc in raw:
            for name, amt in rc.releases.items():
                rel_sum[name] = rel_sum.get(name, 0.0) + float(amt)
                if _shown(amt) is not None:
                    rel_rows[name] = rel_rows.get(name, 0) + 1
        today_releases = [
            {"name": n, "amount": a, "rows": rel_rows.get(n, 0)}
            for n, a in rel_sum.items() if _shown(a) is not None
        ]
        today_releases.sort(key=lambda r: -abs(r["amount"]))

        def _sum(field_name: str) -> float | None:
            return _shown(sum(getattr(rc, field_name) or 0.0 for rc in raw))

        today = {
            "releases": today_releases,
            "revisions": _sum("revisions"),
            "markets": _sum("markets"),
            "model_update": _sum("model_update"),
            "aggregation": agg,
            "bridge_change": sum_totals + agg,
            "headline_change": headline_change,
        }

    excluded = {p.column for p in display.predictors.values()} | set(daily_hf_mapped)
    also_new = [
        display.other_inputs.get(s) or _humanize(s) for s in attribution.new_series if s not in excluded
    ]

    weights = (result.ensemble_audit or {}).get("effective_weights") or {}
    blend = {
        k: round(100 * float(weights[k]))
        for k in ("bridge", "factor", "kalman")
        if weights.get(k) is not None
    }

    return {
        "quarter": str(result.target_quarter).rpartition("-")[2],
        "status": attribution.status,
        "new_quarter": attribution.new_quarter,
        "rows": rows,
        "bridge_total": bridge_total,
        "components_sum": components_sum,
        "aggregation": bridge_total - components_sum,
        "today": today,
        "also_new": also_new,
        "blend": blend,
        "headline": float(result.ensemble_headline),
        "na_rows": na_rows,
    }


def save_attribution_state(state: dict, path: Path, keep: int = 10) -> None:
    """Persist ``state`` under its date, keeping the last ``keep`` dates.

    Re-saving the same date replaces it (idempotent rerun). Atomic write.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data[str(state["date"])] = state
    data = {k: data[k] for k in sorted(data)[-keep:]}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_previous_attribution_state(path: Path, before_date: str) -> dict | None:
    """Latest entry dated strictly before ``before_date``; None on any problem."""
    try:
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            return None
        dates = [d for d in data if isinstance(d, str) and d < str(before_date)]
        if not dates:
            return None
        entry = data[max(dates)]
        return entry if isinstance(entry, dict) else None
    except Exception:
        return None
