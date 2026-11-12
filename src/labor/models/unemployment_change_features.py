"""Calendar-month features for the ΔUNRATE delta and move challengers.

Ported from the retired labor repo (commit 6443f26) and adapted to the
`labor-monthly-calendar-v1` conventions in ``monthly_features``: a lag of one
for month M always means calendar month M-1, carries are explicit and bounded,
and fitting and inference share one builder. The retired implementation looked
up inference inputs positionally, so its own-change feature used Δ(M-2) live
while training used Δ(M-1); calendar alignment removes that mismatch.

Specs are ``{name, lag, transform, max_carry_months, source}``. ``transform`` is
``level`` or ``diff`` (calendar month-on-month change; a missing month yields a
missing change rather than a change across the gap). ``source: self`` means
the target column (``config.key``).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from labor.models.monthly_features import calendar_frame, forecast_features

CHANGE_FEATURE_VERSION = 'labor-unemployment-change-v1'
COVID_START = pd.Timestamp('2020-03-01')
COVID_END = pd.Timestamp('2020-06-01')

# Retired-repo configs, with explicit zero carries: a lag-0 claims input must be
# the target month's own (possibly partial-month) value, and the anchor month's
# unemployment must actually be released.
CLAIMS_SPECS = [
    {'name': 'icsa_monthly_avg', 'lag': 0, 'transform': 'level', 'max_carry_months': 0},
    {'name': 'icsa_monthly_avg', 'lag': 0, 'transform': 'diff', 'max_carry_months': 0},
    {'name': 'ccsa_monthly_avg', 'lag': 0, 'transform': 'level', 'max_carry_months': 0},
    {'name': 'ccsa_monthly_avg', 'lag': 0, 'transform': 'diff', 'max_carry_months': 0},
]
MOVE_PREDICTORS = CLAIMS_SPECS + [
    {'name': 'unemployment', 'source': 'self', 'lag': 1, 'transform': 'diff', 'max_carry_months': 0}]
DELTA_PREDICTORS = CLAIMS_SPECS + [
    {'name': 'unemployment', 'source': 'self', 'lag': 1, 'transform': 'level', 'max_carry_months': 0}]


def _column(spec, key):
    base = key if spec.get('source') == 'self' else spec['name']
    transform = spec.get('transform', 'level')
    if transform not in ('level', 'diff'):
        raise ValueError(f'Unsupported transform: {transform}')
    return base if transform == 'level' else f'{base}__diff'


def _monthly_specs(predictors, key):
    """Translate to ``monthly_features`` specs (all non-self so diffs work)."""
    out = []
    for spec in predictors:
        lag = spec.get('lag', 0)
        if spec.get('source') == 'self' and (not isinstance(lag, int) or lag < 1):
            raise ValueError('Target-derived inputs need a positive lag')
        out.append({'name': _column(spec, key), 'lag': lag,
                    'max_carry_months': spec.get('max_carry_months', 0)})
    return out


def derived_frame(monthly_df, key, predictors, through=None):
    """Calendar frame with ``__diff`` columns computed before any carry."""
    panel = calendar_frame(monthly_df, through)
    for spec in predictors:
        if spec.get('transform', 'level') != 'diff':
            continue
        base = key if spec.get('source') == 'self' else spec['name']
        if base in panel:
            panel[f'{base}__diff'] = pd.to_numeric(panel[base], errors='coerce').diff()
    return panel


def training_panel(monthly_df, key, predictors, train_end, exclude_covid=True):
    """Rows with finite features, Δtarget and prior level, through train_end."""
    if key not in monthly_df or monthly_df.empty:
        return pd.DataFrame(), []
    panel = derived_frame(monthly_df, key, predictors)
    specs = _monthly_specs(predictors, key)
    values = {}
    for spec in specs:
        if spec['name'] not in panel:
            continue
        series = pd.to_numeric(panel[spec['name']], errors='coerce').replace([np.inf, -np.inf], np.nan)
        if spec['max_carry_months']:
            series = series.ffill(limit=spec['max_carry_months'])
        values[f"{spec['name']}_lag{spec['lag']}"] = series.shift(spec['lag'])
    columns = list(values)
    target = pd.to_numeric(panel[key], errors='coerce')
    frame = pd.DataFrame(values, index=panel.index)
    frame['_delta'] = target.diff()
    frame['_prev_level'] = target.shift(1)
    frame = frame.loc[:pd.Timestamp(train_end)].dropna()
    if exclude_covid:
        frame = frame[~((frame.index >= COVID_START) & (frame.index <= COVID_END))]
    return frame, columns


def forecast_inputs(monthly_df, key, predictors, date, columns):
    """Calendar-aligned inputs for target month ``date`` plus the anchor level.

    The anchor is the released level for month M-1 only; it is never carried
    from an earlier month, so a forecast made before the prior month's release
    is explicitly unavailable instead of silently becoming a two-step forecast.
    """
    period = pd.Timestamp(date).to_period('M')
    panel = derived_frame(monthly_df, key, predictors, through=period.start_time)
    config = SimpleNamespace(key=key, predictors=_monthly_specs(predictors, key))
    features, audit = forecast_features(panel, config, period.start_time, columns)
    anchor_month = (period - 1).start_time
    anchor = panel[key].get(anchor_month, np.nan) if key in panel else np.nan
    anchor = float(anchor) if pd.notna(anchor) else np.nan
    audit['_anchor'] = {'requested_period': str(period - 1),
                        'status': 'observed' if np.isfinite(anchor) else 'missing',
                        'value': anchor if np.isfinite(anchor) else None}
    return features, audit, anchor
