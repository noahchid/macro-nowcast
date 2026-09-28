"""Matching released-error bands for the claims point forecast (item 32).

Intervals and threshold probabilities use log errors log(first release / forecast)
from at most 52 earlier released targets at the same horizon bucket, as validated
in docs/CLAIMS_STABILITY.md. The seed holds replayed errors of the exact production
specification at 1 and 7 days before release; observed errors come from archived
daily forecasts of the current model version paired with first-release values
captured the first time a week is published.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT, DATA_PROC

SEED_PATH = ROOT / 'src/labor/config/claims_error_seed.csv'
FIRST_RELEASE_PATH = DATA_PROC / 'claims_first_release.csv'
RECORDS_ROOT = ROOT / 'forecast_archive/records'
WINDOW = 52
MINIMUM = 26
RELEASE_LAG = pd.Timedelta(days=5)  # Saturday reference week → Thursday release
COLUMNS = ['target_period', 'horizon_days', 'release_date', 'log_error', 'source']


def release_date(target):
    return pd.Timestamp(target).normalize() + RELEASE_LAG


def bucket(horizon_days):
    """Mon–Wed forecasts use 1-day errors; Thu–Fri forecasts use 7-day errors."""
    if 1 <= horizon_days <= 3:
        return 1
    if 6 <= horizon_days <= 7:
        return 7
    return None


def load_seed(path=SEED_PATH):
    seed = pd.read_csv(path, parse_dates=['target_period', 'release_date'])
    return seed.assign(source='replay')[COLUMNS]


def record_first_release(weekly, path=FIRST_RELEASE_PATH):
    """Store the latest published week's value once; later revisions never replace it."""
    known = pd.to_numeric(weekly.get('icsa', pd.Series(dtype=float)), errors='coerce').dropna()
    if known.empty:
        return
    week = pd.Timestamp(known.index.max()).normalize()
    path = Path(path)
    saved = (pd.read_csv(path, parse_dates=['target_period']) if path.exists()
             else pd.DataFrame(columns=['target_period', 'actual_first']))
    if (pd.to_datetime(saved.target_period) == week).any():
        return
    row = pd.DataFrame({'target_period': [week], 'actual_first': [float(known.loc[known.index.max()])]})
    saved = pd.concat([saved, row], ignore_index=True).sort_values('target_period')
    path.parent.mkdir(parents=True, exist_ok=True)
    saved.to_csv(path, index=False, date_format='%Y-%m-%d')


def observed_errors(records_root=RECORDS_ROOT, first_release=None):
    """Errors of archived current-version forecasts made exactly 1 or 7 days before release."""
    from labor.models.claims_model import FEATURE_VERSION
    empty = pd.DataFrame(columns=COLUMNS)
    if first_release is None:
        path = Path(FIRST_RELEASE_PATH)
        first_release = pd.read_csv(path, parse_dates=['target_period']) if path.exists() else None
    folder = Path(records_root) / 'labor_claims'
    if first_release is None or first_release.empty or not folder.exists():
        return empty
    actual = first_release.set_index(pd.to_datetime(first_release.target_period)).actual_first
    rows = {}
    for path in sorted(folder.glob('*/*.json')):
        record = json.loads(path.read_text())
        signal = record.get('signal') or {}
        alignment = (signal.get('components') or {}).get('input_alignment') or {}
        point = signal.get('point_estimate')
        # Only same-day live forecasts; restated reruns may have seen later data.
        if record.get('provenance') != 'observed_run' or alignment.get('feature_version') != FEATURE_VERSION:
            continue
        if point is None or not np.isfinite(point) or point <= 0:
            continue
        target = pd.Timestamp(signal.get('target_period') or record.get('target_period'))
        released = release_date(target)
        horizon = (released - pd.Timestamp(record['run_date'])).days
        if horizon not in (1, 7) or target not in actual.index:
            continue
        # One error per target and horizon; a same-day rerun replaces the earlier receipt.
        rows[(target, horizon)] = dict(target_period=target, horizon_days=horizon, release_date=released,
                                       log_error=float(np.log(actual.loc[target] / point)), source='observed')
    return pd.DataFrame(list(rows.values()), columns=COLUMNS) if rows else empty


def all_errors(records_root=RECORDS_ROOT, first_release=None):
    seed = load_seed()
    observed = observed_errors(records_root, first_release)
    combined = pd.concat([seed, observed], ignore_index=True) if len(observed) else seed
    return combined.drop_duplicates(['target_period', 'horizon_days'], keep='last')


def matching_errors(errors, horizon_bucket, as_of, window=WINDOW, minimum=MINIMUM):
    """Log errors released strictly before the forecast day, same bucket, newest `window`."""
    cutoff = pd.Timestamp(as_of).normalize()
    prior = errors[(errors.horizon_days == horizon_bucket) & (errors.release_date < cutoff)]
    prior = prior[np.isfinite(prior.log_error)].sort_values('release_date').tail(window)
    return prior.log_error.to_numpy(dtype=float) if len(prior) >= minimum else None


def band(point, errors, confidence=0.90):
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(errors, [alpha, 1 - alpha])
    return float(point * np.exp(lo)), float(point * np.exp(hi))


def samples(point, errors, n, rng):
    return point * np.exp(rng.choice(errors, size=n, replace=True))
