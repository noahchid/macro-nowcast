"""Shared calendar-month feature construction for fitting and inference."""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURE_VERSION = 'labor-monthly-calendar-v1'


def calendar_frame(frame, through=None):
    panel = frame.copy()
    panel.index = pd.DatetimeIndex(panel.index).to_period('M').to_timestamp()
    if panel.index.has_duplicates:
        raise ValueError('Monthly features require one row per reference month')
    panel = panel.sort_index()
    if panel.empty:
        return panel
    end = max(panel.index.max(), pd.Timestamp(through).to_period('M').start_time) if through is not None else panel.index.max()
    return panel.reindex(pd.date_range(panel.index.min(), end, freq='MS'))


def feature_specs(config, fallback=False):
    specs = [{'name': f'{config.key}_ar1', 'source': 'self', 'lag': 1}] if fallback else config.predictors
    for pred in specs:
        lag = pred.get('lag', 0)
        own = pred.get('source') == 'self'
        if not isinstance(lag, int) or lag < (1 if own else 0):
            raise ValueError('Monthly lags must be nonnegative integers; target lags must be positive')
        carry = pred.get('max_carry_months', 1 if own else 3)
        if not isinstance(carry, int) or carry < 0:
            raise ValueError('max_carry_months must be a nonnegative integer')
        column = config.key if own else pred.get('name', '')
        name = f'{config.key}_ar{lag}' if own else f'{column}_lag{lag}'
        yield name, column, lag, carry


def feature_panel(frame, config, through=None, fallback=False):
    panel = calendar_frame(frame, through)
    values, origins = {}, {}
    for name, column, lag, carry in feature_specs(config, fallback):
        if column not in panel:
            continue
        series = pd.to_numeric(panel[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
        origin = pd.Series(panel.index, index=panel.index).where(series.notna())
        if carry:
            series, origin = series.ffill(limit=carry), origin.ffill(limit=carry)
        values[name] = series.shift(lag)
        origins[name] = origin.shift(lag)
    return pd.DataFrame(values, index=panel.index), pd.DataFrame(origins, index=panel.index), panel


def forecast_features(frame, config, date, columns, fallback=False, prev_values=None):
    period = pd.Timestamp(date).to_period('M')
    panel = calendar_frame(frame, period.start_time)
    recursive = set()
    for i, value in enumerate(prev_values or []):
        month = (period-i-1).start_time
        panel.loc[month, config.key] = value
        recursive.add(month)
    values, origins, _ = feature_panel(panel, config, through=period.start_time, fallback=fallback)
    specs = {name: (column, lag) for name, column, lag, _ in feature_specs(config, fallback)}
    features, audit = {}, {}
    for name in columns:
        column, lag = specs[name]
        requested = period-lag
        value = values.at[period.start_time, name] if name in values and period.start_time in values.index else np.nan
        origin = origins.at[period.start_time, name] if name in origins and period.start_time in origins.index else pd.NaT
        actual_period = origin.to_period('M') if pd.notna(origin) else None
        age = requested.ordinal-actual_period.ordinal if actual_period is not None else None
        features[name] = float(value)
        audit[name] = {'requested_period': str(requested),
                       'source_period': str(actual_period) if actual_period else None,
                       'carried_months': age,
                       'status': 'missing' if not np.isfinite(value) else 'recursive_forecast' if column == config.key and origin in recursive else 'carried_forward' if age else 'observed',
                       'value': float(value) if np.isfinite(value) else None}
    return features, audit
