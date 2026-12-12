"""Release-to-release CPI nowcast: our y/y path converted to the m/m the release prints.

"Ours" is ``NowcastResult.forecast_path[next_unpublished_month]`` (the month the next CPI
release covers), not the run's calendar target month. The m/m uses SA index levels
(CPIAUCSL / CPILFESL) at t-1 and t-12 from the official-values dict.
"""
from __future__ import annotations

import math

import pandas as pd

HEADLINE_LEVEL_ID = 'CPIAUCSL'
CORE_LEVEL_ID = 'CPILFESL'


def mom_from_yoy(yoy: float, level_t_minus_12: float, level_t_minus_1: float) -> float:
    """m/m % implied by a y/y % and the index levels a year ago and last month."""
    return ((1 + yoy / 100) * level_t_minus_12 / level_t_minus_1 - 1) * 100


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _mom(yoy, series: dict | None, reference: pd.Timestamp):
    yoy = _number(yoy)
    if yoy is None or not series:
        return None
    prior = (reference - pd.DateOffset(months=1)).strftime('%Y-%m-01')
    year_ago = (reference - pd.DateOffset(months=12)).strftime('%Y-%m-01')
    l1, l12 = _number(series.get(prior)), _number(series.get(year_ago))
    if not l1 or l12 is None:
        return None
    return mom_from_yoy(yoy, l12, l1)


def release_nowcast(result, levels: dict[str, dict[str, float]]) -> dict | None:
    month = getattr(result, 'next_unpublished_month', None)
    if month is None:
        return None
    reference = pd.Timestamp(month).to_period('M').to_timestamp()
    key = reference.strftime('%Y-%m')
    entry = (getattr(result, 'forecast_path', None) or {}).get(key)
    if not entry:
        return None
    levels = levels or {}
    headline, core = entry.get('headline'), entry.get('core')
    return {'reference': key, 'headline_yoy': headline, 'core_yoy': core,
            'headline_mom': _mom(headline, levels.get(HEADLINE_LEVEL_ID), reference),
            'core_mom': _mom(core, levels.get(CORE_LEVEL_ID), reference),
            'items_yoy': dict(entry.get('items') or {})}


def release_signals(nowcast: dict) -> list[dict]:
    out = []
    for system, field in (('cpi_headline_mom', 'headline_mom'), ('cpi_core_mom', 'core_mom')):
        value = _number((nowcast or {}).get(field))
        if value is not None:
            out.append({'system': system, 'target_period': nowcast['reference'], 'point_estimate': value})
    return out
