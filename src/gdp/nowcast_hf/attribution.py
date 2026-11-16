"""Day-over-day attribution of the nowcast by named source, and the GDP card's view.

Each row is linear (``value = const + sum(coef * feature)``, ``rows.predict_row``), so with
unchanged coefficients a row's change splits exactly into ``weight * coef * Δfeature``
pieces. ``attribute`` groups the pieces by source (``SOURCE_NAMES``, from each input's
``group``; a bridge monthly input is named by its release, as in the forecast attribution):

* **credit rule:** a source is credited in a row only if one of that row's inputs from the
  source has a newer ``last_obs`` than yesterday, or one it lacked yesterday (the forecast
  attribution's "new release" rule, applied to weekly and daily sources too); otherwise its
  pieces are ``revisions``;
* the AR term's change, and float residue, are ``revisions``;
* **model update:** when the coefficients changed (a refit) or the row switched model kind
  (``main`` <-> ``ar_only``, ruling R11), the whole row change is ``model update``.

Row changes are contribution changes (``weight * Δrow`` for the five growth rows,
``Δrow`` at weight 1.0 for inventories and net exports), so per row
``sum(sources) + revisions + model_update == total`` and, over the rows,
``sum(totals) + unavailable_change == headline_change``, both to float precision.
``unavailable_change`` is the contribution change of rows that were ``n/a`` on one of
the two days (their row ``total`` is None); footer line 1 shows it as its own
``rows n/a`` term, so the row changes and that term sum to the line's total.

``build_view`` turns today's output plus the attribution into the renderer-ready dict for
the GDP card (Layout A): the same top-level keys as
``gdp.nowcast.attribution.build_components_view``, plus each row's ``monthly_line`` and
``weekly_lines``, the headline status, and the three footer strings. Persistence follows
the forecast attribution (``save_attribution_state`` / ``load_previous_attribution_state``).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

from gdp.nowcast.attribution import (
    COEF_TOL, _MINUS, _clean, _quarter_label, _shown, _signed,
    load_previous_attribution_state, save_attribution_state,
)
from gdp.nowcast.display_config import load_display_config
from gdp.nowcast_hf.config import NOWCAST_CONFIG_PATH, NowcastConfig, enabled_inputs
from gdp.nowcast_hf.features import feature_sources
from gdp.nowcast_hf.range import bucket_for
from shared.paths import DATA_PROC

SCHEMA = 1
STATE_PATH = DATA_PROC / "gdp_nowcast_attribution_state.json"
BACKTEST_PATH = NOWCAST_CONFIG_PATH.parent / "gdp_nowcast_backtest.json"

# Display name of each input group: the name a credited source carries on the card.
# bridge_monthly is named per input by its release (gdp_display.yaml), else MONTHLY_FALLBACK.
SOURCE_NAMES = {
    "dts": "Daily Treasury Statement",
    "eia_gasoline": "EIA gasoline (weekly)",
    "eia_stocks": "EIA petroleum stocks (weekly)",
    "claims": "Initial claims",
    "mortgage": "Mortgage rate",
    "markets": "Markets",
    "capex_surveys": "Fed capex surveys",
    "advance_trade": "Advance goods trade",
    "advance_inventories": "Advance inventories",
}
MONTHLY_FALLBACK = "Monthly data"
HIGH_FREQUENCY = ("weekly", "daily")
AR_ONLY_LINE = "Constant + AR only (no current-quarter data yet)"
# Weekly/daily 'diff' features are level changes in the series' own units: (scale, decimals, unit).
DIFF_UNITS = {"eia_stocks": (1e-3, 1, "M bbl"), "mortgage": (1.0, 2, " pt")}
BACKTEST_COPY = "Nowcast backtest MAE {n:.1f} pp · forecast {f:.1f} pp (2016–, ex-2020) at this horizon"


# --------------------------------------------------------------------------- helpers


@lru_cache(maxsize=1)
def _release_names() -> dict[str, str]:
    return {name: p.release for name, p in load_display_config().predictors.items()}


def source_name(input_name: str, group: str) -> str:
    if group == "bridge_monthly":
        return _release_names().get(input_name, MONTHLY_FALLBACK)
    return SOURCE_NAMES.get(group) or group.replace("_", " ").capitalize()


def _specs(cfg: NowcastConfig) -> dict[str, object]:
    return {spec.name: spec for row in cfg.rows.values() for spec in row.inputs}


def _contribution(cfg: NowcastConfig, key: str, value) -> float | None:
    """The row's headline contribution, by ``headline``'s own formula; None when n/a."""
    if value is None or not math.isfinite(float(value)):
        return None
    return cfg.weights[key] * float(value) if key in cfg.weights else float(value)


def _quarter_id(ts) -> str:
    p = pd.Timestamp(ts).to_period("Q")
    return f"{p.year}-Q{p.quarter}"


def _period(iso: str, frequency: str) -> str:
    ts = pd.Timestamp(iso)
    if frequency == "weekly":
        return f"wk {ts:%b} {ts.day}"
    if frequency == "daily":
        return f"{ts:%b} {ts.day}"
    return f"{ts:%b}"


def _pp(x: float, digits: int = 2) -> str:
    v = round(float(x), digits)
    return _signed(f"{abs(v):.{digits}f}", v if v != 0 else 0.0)


def _pct(x: float) -> str:
    v = round(float(x), 1)
    return (_MINUS if v < 0 else "") + f"{abs(v):.1f}%"


def _stale_key(spec) -> str:
    """The ``stale_sources`` key of an input (as ``compute._stale_sources`` names them)."""
    if spec.source == "forecast_hf":
        return "claims" if spec.series == "ICSA" else "markets"
    return spec.source


# --------------------------------------------------------------------------- state


def build_state(output, cfg: NowcastConfig) -> dict:
    """JSON-able snapshot of today's rows for tomorrow's diff."""
    rows, last_obs = {}, {}
    for key, r in output.rows.items():
        rows[key] = {
            "value": _clean(r.value),
            "contribution": _clean(_contribution(cfg, key, r.value)),
            "coefs": _clean(r.coefs),
            "features": _clean(r.features),
            "kind_used": r.kind_used,
        }
        last_obs.update(r.last_obs)
    h = output.headline
    return {
        "schema": SCHEMA,
        "date": pd.Timestamp(output.date).date().isoformat(),
        "target_quarter": _quarter_id(output.target_quarter),
        "rows": rows,
        "last_obs": dict(sorted(last_obs.items())),
        "headline": {"value": _clean(h.value), "status": h.status, "missing": list(h.missing),
                     "contributions": _clean(h.contributions)},
    }


def save_state(state: dict, path: Path = STATE_PATH, keep: int = 10) -> None:
    save_attribution_state(state, path, keep)


def load_previous_state(before_date: str, path: Path = STATE_PATH) -> dict | None:
    return load_previous_attribution_state(path, before_date)


# --------------------------------------------------------------------------- attribution


def _empty_row(total: float | None) -> dict:
    return {"total": total, "sources": {}, "periods": {}, "revisions": 0.0, "model_update": 0.0}


def _model_changed(t: dict, y: dict) -> bool:
    tc, yc = t.get("coefs") or {}, y.get("coefs") or {}
    if t.get("kind_used") != y.get("kind_used") or set(tc) != set(yc):
        return True
    return any(tc[k] is None or yc[k] is None or abs(tc[k] - yc[k]) > COEF_TOL for k in tc)


def _attribute_row(key: str, t: dict, y: dict, cfg: NowcastConfig, groups: dict, specs: dict,
                   advanced: dict[str, str]) -> dict:
    total = t["contribution"] - y["contribution"]
    if _model_changed(t, y):
        row = _empty_row(total)
        row["model_update"] = total
        return row
    weight = cfg.weights.get(key, 1.0)
    coefs, ft, fy = t["coefs"], t.get("features") or {}, y.get("features") or {}
    by_source: dict[str, list[str]] = {}
    for name in coefs:
        if name in groups:
            by_source.setdefault(source_name(name, groups[name]), []).append(name)
    row = _empty_row(total)
    covered = set()
    for src, names in by_source.items():
        amount = sum(weight * coefs[n] * ((ft.get(n) or 0.0) - (fy.get(n) or 0.0)) for n in names)
        covered.update(names)
        new = [n for n in names if n in advanced]
        if new:
            row["sources"][src] = amount
            latest = max(new, key=lambda n: advanced[n])
            row["periods"][src] = _period(advanced[latest], specs[latest].frequency)
        else:
            row["revisions"] += amount
    for name in coefs:  # the AR term (and anything without a group): revisions
        if name != "const" and name not in covered:
            row["revisions"] += weight * coefs[name] * ((ft.get(name) or 0.0) - (fy.get(name) or 0.0))
    row["revisions"] += total - (sum(row["sources"].values()) + row["revisions"])
    return row


def attribute(today: dict, yesterday: dict | None, cfg: NowcastConfig) -> dict:
    """Split today's change by row and named source (module docstring)."""
    out = {"status": "no_yesterday", "new_quarter": None, "rows": {}, "headline_change": None,
           "unavailable_change": 0.0, "advanced": {}}
    if not yesterday or yesterday.get("schema") != today.get("schema"):
        return out
    if yesterday.get("target_quarter") != today.get("target_quarter"):
        return {**out, "status": "new_quarter", "new_quarter": _quarter_label(today.get("target_quarter", ""))}
    t_obs, y_obs = today.get("last_obs") or {}, yesterday.get("last_obs") or {}
    advanced = {n: d for n, d in t_obs.items() if n not in y_obs or d > y_obs[n]}
    groups, specs = feature_sources(cfg), _specs(cfg)
    rows, unavailable = {}, 0.0
    for key in cfg.rows:
        t, y = (today["rows"].get(key) or {}), (yesterday["rows"].get(key) or {})
        if t.get("contribution") is None or y.get("contribution") is None:
            unavailable += (t.get("contribution") or 0.0) - (y.get("contribution") or 0.0)
            rows[key] = _empty_row(None)
            continue
        rows[key] = _attribute_row(key, t, y, cfg, groups, specs, advanced)
    th, yh = (today.get("headline") or {}).get("value"), (yesterday.get("headline") or {}).get("value")
    change = th - yh if th is not None and yh is not None else None
    return {**out, "status": "ok", "rows": rows, "headline_change": change, "unavailable_change": unavailable,
            "advanced": advanced}


def safe_attribute(today: dict, yesterday: dict | None, cfg: NowcastConfig) -> tuple[dict, str | None]:
    """``attribute`` that degrades to ``no_yesterday`` on an unusable stored state."""
    try:
        return attribute(today, yesterday, cfg), None
    except Exception as e:  # noqa: BLE001 - a corrupt state file must never fail the run
        return (attribute(today, None, cfg),
                f"GDP nowcast attribution: yesterday's state unusable ({type(e).__name__}: {e}); no comparison")


# --------------------------------------------------------------------------- view


def _used(out, spec) -> bool:
    """The fitted row predicted with this input today: in its main model's coefs and features."""
    return (out.kind_used == "main" and spec.name in out.coefs and spec.name in out.features
            and out.features[spec.name] is not None and math.isfinite(float(out.features[spec.name])))


def _feature_text(spec, value: float) -> str:
    if spec.transform == "yoy":
        return f"{_pp(value, 1)}% y/y QTD"
    scale, digits, unit = DIFF_UNITS.get(spec.group, (1.0, 2, ""))
    return f"QTD avg {_pp(value * scale, digits)}{unit} vs last qtr avg"


def _weekly_lines(out, specs, stale: dict) -> list[str]:
    lines = []
    for spec in specs:
        if spec.frequency not in HIGH_FREQUENCY or not _used(out, spec):
            continue
        name = spec.display[:1].upper() + spec.display[1:]
        text = f"{name} {_feature_text(spec, out.features[spec.name])}"
        if spec.name in out.last_obs:
            text += f" ({_period(out.last_obs[spec.name], spec.frequency)})"
        if _is_stale(spec, stale):
            text += " (stale)"
        lines.append(text)
    return lines


def _is_stale(spec, stale: dict) -> bool:
    return _stale_key(spec) in stale or spec.group in stale


def _monthly_line(out, specs, stale: dict) -> str | None:
    """One indicator: the most recently observed monthly input the row used, with its own
    month (config order breaks ties), then ``+N more`` for the row's other monthly inputs.
    ``(stale)`` marks a stale shown input; ``+N more (stale)`` a stale one among the rest."""
    if out.kind_used == "ar_only":
        return AR_ONLY_LINE
    used = [s for s in specs if s.frequency == "monthly" and _used(out, s)]
    if not used:
        return None
    shown = max(used, key=lambda s: out.last_obs.get(s.name, ""))
    text = shown.display[:1].upper() + shown.display[1:]
    if shown.name in out.last_obs:
        text += f" ({_period(out.last_obs[shown.name], 'monthly')})"
    if _is_stale(shown, stale):
        text += " (stale)"
    rest = [s for s in used if s is not shown]
    if rest:
        text += f" +{len(rest)} more" + (" (stale)" if any(_is_stale(s, stale) for s in rest) else "")
    return text


def _today_line(today: dict) -> str:
    parts = [f"{r['name']} {_pp(r['amount'])}" for r in today["releases"]]
    for key, label in (("revisions", "revisions"), ("model_update", "model update"),
                       ("rows_unavailable", "rows n/a")):
        if today[key] is not None:
            parts.append(f"{label} {_pp(today[key])}")
    return "Nowcast today: " + (" · ".join(parts) or "no material change") + f" → {_pp(today['headline_change'])}"


def _rows_sum_line(head: float | None, forecast: dict | None, blend: dict) -> str | None:
    if forecast is None or head is None or forecast.get("value") is None:
        return None
    out = f"Rows sum to the nowcast {_pct(head)} · Forecast {_pct(forecast['value'])}"
    parts = [f"{label} {blend[k]}%" for k, label in (("bridge", "bridge"), ("factor", "factor"),
                                                     ("kalman", "Kalman")) if k in blend]
    return out + (" blends " + " · ".join(parts) if parts else "")


def build_view(output, attribution: dict, cfg: NowcastConfig, gate: dict | None, backtest_line: str | None,
               forecast: dict | None = None) -> dict:
    """Renderer-ready dict for the GDP card (module docstring). ``backtest_line`` is footer
    line 3, already formatted (``backtest_line()``); ``forecast`` is
    ``{"value": %, "weights": {"bridge", "factor", "kalman": shares 0-1}}`` and footer line 2
    is rendered only when it is given (ruling R16). Floats stay unrounded except where the
    hide rule turns them into None."""
    status = attribution.get("status", "no_yesterday")
    a_rows = (attribution.get("rows") or {}) if status == "ok" else {}
    kept: dict[str, list] = {}
    for key, spec in enabled_inputs(cfg, gate):
        kept.setdefault(key, []).append(spec)
    stale = output.stale_sources or {}

    rows, na_rows = [], []
    for key, row_spec in cfg.rows.items():
        out = output.rows.get(key)
        contribution = _contribution(cfg, key, out.value) if out is not None else None
        if contribution is None:
            na_rows.append(row_spec.label)
        specs = kept.get(key, [])
        monthly = _monthly_line(out, specs, stale) if contribution is not None else None
        weekly = _weekly_lines(out, specs, stale) if contribution is not None else []
        rc = a_rows.get(key) or {}
        releases = sorted(
            ({"name": n, "month": rc["periods"].get(n, ""), "amount": float(a)}
             for n, a in (rc.get("sources") or {}).items() if _shown(a) is not None),
            key=lambda r: -abs(r["amount"]))
        rows.append({
            "key": key, "label": row_spec.label, "contribution": contribution,
            "kind_used": out.kind_used if out is not None else "",
            "indicator_text": monthly, "monthly_line": monthly, "weekly_lines": weekly,
            "change": rc.get("total"), "tinted": bool(releases), "releases": releases,
            "revisions": _shown(rc.get("revisions")), "markets": None,
            "model_update": _shown(rc.get("model_update")),
        })
    rows.sort(key=lambda r: (r["contribution"] is None, -(r["contribution"] or 0.0)))

    head = output.headline
    head_value = float(head.value) if math.isfinite(float(head.value)) else None
    components_sum = float(sum(head.contributions.values())) if head_value is not None else None

    today, change = None, attribution.get("headline_change")
    if status == "ok" and change is not None:
        raw = [r for r in a_rows.values() if r.get("total") is not None]
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for r in raw:
            for name, amt in r["sources"].items():
                sums[name] = sums.get(name, 0.0) + float(amt)
                if _shown(amt) is not None:
                    counts[name] = counts.get(name, 0) + 1
        releases = sorted(({"name": n, "amount": a, "rows": counts.get(n, 0)}
                           for n, a in sums.items() if _shown(a) is not None), key=lambda r: -abs(r["amount"]))
        model_update = sum(r["model_update"] for r in raw)
        today = {
            "releases": releases,
            "revisions": _shown(sum(r["revisions"] for r in raw)),
            "markets": None,
            "model_update": _shown(model_update),
            # Contribution change of rows n/a on one of the two days (their row change is None).
            "rows_unavailable": _shown(float(attribution.get("unavailable_change") or 0.0)),
            "aggregation": 0.0,
            "bridge_change": float(change),
            "headline_change": float(change),
        }

    weights = (forecast or {}).get("weights") or {}
    blend = {k: round(100 * float(weights[k])) for k in ("bridge", "factor", "kalman") if weights.get(k) is not None}
    note = {"no_yesterday": "No comparison with yesterday available",
            "new_quarter": f"New quarter: {attribution.get('new_quarter') or ''}"}.get(status)
    if status == "ok" and today is None:
        note = "No comparison with yesterday available"

    return {
        "quarter": f"Q{pd.Timestamp(output.target_quarter).quarter}",
        "status": status,
        "new_quarter": attribution.get("new_quarter"),
        "rows": rows,
        "bridge_total": head_value,
        "components_sum": components_sum,
        "aggregation": 0.0 if head_value is not None else None,
        "today": today,
        "also_new": [],  # every nowcast input belongs to a row
        "blend": blend,
        "headline": head_value,
        "na_rows": na_rows,
        "headline_status": head.status,
        "missing_rows": list(head.missing),
        "headline_change": float(change) if today is not None else None,
        "ci": list(output.ci) if output.ci is not None else None,
        "status_note": note,
        "footer": {
            "today": _today_line(today) if today is not None else None,
            "rows_sum": _rows_sum_line(head_value, forecast, blend),
            "backtest": backtest_line,
        },
    }


# --------------------------------------------------------------------------- backtest footer


def load_backtest_table(path: Path | None = None) -> dict | None:
    path = Path(path or BACKTEST_PATH)
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def backtest_line(days_to_release: float, table: dict | None) -> str | None:
    """Footer line 3 for today's horizon bucket (``range.bucket_for``), from the committed
    backtest table (``nowcast_hf_report.backtest_table``); None without a figure for it."""
    entry = ((table or {}).get("buckets") or {}).get(bucket_for(days_to_release)) or {}
    n, f = entry.get("nowcast_mae"), entry.get("forecast_mae")
    if n is None or f is None or not entry.get("dates"):
        return None
    return BACKTEST_COPY.format(n=float(n), f=float(f))
