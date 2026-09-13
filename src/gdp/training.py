"""Production GDP training bounds, independent of historical evaluation start."""
from __future__ import annotations
import hashlib
import json
import numpy as np
import pandas as pd

POLICY = 'expanding_retrieved_completed_quarter_v1'


def production_training_inputs(monthly, quarterly, config, as_of=None):
    """Bound every model to the same retrieved completed GDP reference quarter.

    Production availability is evidenced by the supplied provider/cache outcome,
    not an invented release date. A just-retrieved same-day actual is usable.
    This helper is not a historical vintage filter; retrospective callers must
    supply observations known at their cutoff before calling it.
    """
    now = pd.Timestamp.now(tz='America/New_York') if as_of is None else pd.Timestamp(as_of)
    if pd.isna(now):
        raise ValueError('Invalid production training date')
    if now.tzinfo is not None:
        now = now.tz_convert('America/New_York').tz_localize(None)
    current_quarter = now.to_period('Q').start_time
    start = pd.Period(config.get('meta', {}).get('train_start', '2005-Q1'), freq='Q').start_time
    target = quarterly.copy()
    target.index = pd.to_datetime(target.index).to_period('Q').start_time
    if target.index.duplicated().any():
        raise ValueError('Duplicate GDP reference quarters')
    if 'gdp_growth' not in target:
        raise ValueError('GDP headline target is required for the shared training cutoff')
    target = target[(target.index >= start) & (target.index < current_quarter)].sort_index()
    headline = pd.to_numeric(target.gdp_growth, errors='coerce')
    known = target.index[np.isfinite(headline)]
    if known.empty:
        raise ValueError('No finite completed GDP target quarter available for training')
    end = known.max()
    target = target.loc[:end].replace([np.inf, -np.inf], np.nan)
    from gdp.data.fred_fetcher import prepare_gdp_inputs
    monthly_train = prepare_gdp_inputs(monthly, config, compute_monthly=False)
    monthly_train.index = pd.to_datetime(monthly_train.index)
    if monthly_train.index.duplicated().any():
        raise ValueError('Duplicate monthly predictor periods')
    monthly_end = end+pd.offsets.QuarterEnd()
    monthly_train = monthly_train.loc[(monthly_train.index >= start) & (monthly_train.index <= monthly_end)].sort_index()
    if monthly_train.empty:
        raise ValueError('No monthly predictor history within GDP training bounds')
    metadata = {'policy': POLICY, 'as_of': str(now.date()), 'train_start': str(start.date()),
        'train_end': str(end.date()), 'monthly_through': str(monthly_end.date()),
        'monthly_observed_start': str(monthly_train.index.min().date()),
        'monthly_observed_end': str(monthly_train.index.max().date()),
        'monthly_rows': len(monthly_train),
        'target_history_sha256': hashlib.sha256(target.sort_index(axis=1).to_json(orient='split', date_format='iso', double_precision=15).encode()).hexdigest(),
        'availability': 'Finite actually retrieved/cached completed-quarter GDP; same-day observed releases permitted.',
        'coefficient_exclusions': 'Existing semantics preserved: configured COVID exclusions clean residual stores, not coefficient training rows.',
        'target_observations': {col: {'n': int(target[col].notna().sum()),
            'last': str(target[col].dropna().index.max().date()) if target[col].notna().any() else None}
            for col in target if col.endswith('_growth')}}
    return monthly_train, target, metadata


def training_signature(metadata, config):
    """Gate on eligible training bounds and specification, never the run date."""
    return {'policy': metadata['policy'], 'train_start': metadata['train_start'],
            'train_end': metadata['train_end'], 'monthly_through': metadata['monthly_through'],
            'target_history_sha256': metadata['target_history_sha256'],
            'config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()}
