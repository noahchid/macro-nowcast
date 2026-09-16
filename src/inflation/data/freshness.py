"""
freshness.py — Per-Predictor Staleness Guard
=============================================
Checks every predictor series used by an active item model and flags any
monthly predictor whose last observation is older than a threshold
(beyond normal publication lag). Stale predictors are surfaced as
prominent report warnings and excluded from value substitution for the
run (the normal fallback mechanics apply instead).

This is the guard that would have caught both the discontinued PPIFCG
series (10 years stale, silently substituted at predict time) and the
broken Manheim feed (6 months stale).
"""

from dataclasses import dataclass

import pandas as pd

# A monthly predictor older than this (in months) is considered stale.
# Normal publication lag for monthly series is 1-2 months; 4 gives headroom
# for delayed releases without tolerating dead feeds.
MAX_PREDICTOR_AGE_MONTHS = 4


@dataclass
class PredictorFreshness:
    """Freshness status of one predictor series."""
    name: str                      # predictor name, e.g. "manheim_yoy"
    items: list                    # item keys that consume this predictor
    last_obs: pd.Timestamp | None  # last non-NaN observation (None = missing)
    age_months: int | None         # age vs run date (None = missing)
    stale: bool


def _age_in_months(last_obs: pd.Timestamp, today: pd.Timestamp) -> int:
    return (today.year - last_obs.year) * 12 + (today.month - last_obs.month)


def _last_obs_for_predictor(name: str, macro_monthly: pd.DataFrame,
                            daily_hf: pd.DataFrame | None) -> pd.Timestamp | None:
    """Latest observation across the monthly frame and the daily store.

    For a YoY predictor "x_yoy" the daily store carries the level series "x";
    the freshest of the two sources wins (daily data is usually ahead of the
    monthly snapshot).
    """
    candidates = []

    if name in macro_monthly.columns:
        lv = macro_monthly[name].last_valid_index()
        if lv is not None:
            candidates.append(pd.Timestamp(lv))

    if daily_hf is not None and not daily_hf.empty:
        base = name[:-4] if name.endswith("_yoy") else name
        for col in (name, base):
            if col in daily_hf.columns:
                if col in ("electricity_price", "electricity_price_yoy"):
                    from inflation.data.daily_fetcher import source_observation_date
                    lv = source_observation_date(daily_hf, col)
                else:
                    lv = daily_hf[col].last_valid_index()
                if lv is not None:
                    candidates.append(pd.Timestamp(lv))

    return max(candidates) if candidates else None


def check_predictor_freshness(
    item_configs: dict,
    macro_monthly: pd.DataFrame,
    daily_hf: pd.DataFrame | None = None,
    today: pd.Timestamp | None = None,
    max_age_months: int = MAX_PREDICTOR_AGE_MONTHS,
) -> list[PredictorFreshness]:
    """
    Audit every exogenous predictor used by any active item model.

    Returns one PredictorFreshness record per distinct predictor name.
    AR terms (_ar1, _ar3, ...) are skipped — they derive from the item's
    own target series.
    """
    today = today or pd.Timestamp.today()

    # predictor name -> sorted list of consuming item keys
    usage: dict[str, set] = {}
    for key, cfg in item_configs.items():
        for pred in cfg.predictors:
            name = pred.get("name", "")
            if not name or name.startswith("_ar"):
                continue
            usage.setdefault(name, set()).add(key)

    records = []
    for name in sorted(usage):
        last_obs = _last_obs_for_predictor(name, macro_monthly, daily_hf)
        if last_obs is None:
            records.append(PredictorFreshness(
                name=name, items=sorted(usage[name]),
                last_obs=None, age_months=None, stale=True,
            ))
            continue
        age = _age_in_months(last_obs, today)
        records.append(PredictorFreshness(
            name=name, items=sorted(usage[name]),
            last_obs=last_obs, age_months=age,
            stale=age > max_age_months,
        ))
    return records


def stale_predictor_names(records: list[PredictorFreshness]) -> set:
    """Names of all stale predictors (for the engine's fallback handling)."""
    return {r.name for r in records if r.stale}


def freshness_warnings(records: list[PredictorFreshness]) -> list[str]:
    """Human-readable warning lines for the daily report header."""
    warnings = []
    for r in records:
        if not r.stale:
            continue
        items = ", ".join(r.items)
        if r.last_obs is None:
            warnings.append(
                f"STALE PREDICTOR: {r.name} has no observations "
                f"(used by: {items}) — fallback in use"
            )
        else:
            warnings.append(
                f"STALE PREDICTOR: {r.name} last observed "
                f"{r.last_obs.strftime('%Y-%m')} ({r.age_months} months old; "
                f"used by: {items}) — fallback in use"
            )
    return warnings
