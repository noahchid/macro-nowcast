"""Dated paired payroll errors from immutable prospective forecast receipts only."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from shared.vintage import read_cache

from shared.forecast_archive import ARCHIVE_ROOT, iter_records
from shared.paths import ROOT
from labor.data.release_outcomes import release_table

NY = 'America/New_York'
PAYEMS_CACHE = ROOT / 'data/processed/fed_vintages/PAYEMS.parquet'


def _cutoff(as_of):
    stamp = pd.Timestamp(as_of)
    if pd.isna(stamp):
        raise ValueError('Invalid learning-history cutoff')
    stamp = stamp.tz_localize(NY) if stamp.tzinfo is None else stamp.tz_convert(NY)
    return stamp.normalize()


def _day(value):
    return date.fromisoformat(str(value))


def _month(value):
    return str(pd.Period(value, freq='M'))


def _finite(value):
    return not isinstance(value, (bool, str)) and value is not None and np.isfinite(float(value))


def _timing(target, forecast_date, emitted_at, record_id, cutoff, release_date=None):
    """Validate receipt timing, including New York calendar boundaries."""
    emitted = pd.Timestamp(emitted_at)
    if pd.isna(emitted) or emitted.tzinfo is None or emitted >= cutoff:
        return False
    local_day = emitted.tz_convert(NY).date()
    forecast_day = _day(forecast_date)
    if not isinstance(record_id, str) or not record_id or local_day != forecast_day:
        return False
    if _month(target) != _month(forecast_day):
        return False
    if release_date is not None:
        released = _day(release_date)
        if not forecast_day < released < cutoff.date() or not local_day < released:
            return False
    return True


def _validated_previous(entry, cutoff):
    if not isinstance(entry, dict):
        return None
    try:
        if not _timing(entry['target_period'], entry['forecast_date'], entry['emitted_at'],
                       entry['record_id'], cutoff, entry['release_date']):
            return None
        if not all(_finite(entry[k]) for k in ('actual_first', 'ols_forecast', 'ridge_forecast', 'ols_error', 'ridge_error')):
            return None
        for model in ('ols', 'ridge'):
            if not np.isclose(entry[f'{model}_error'], entry[f'{model}_forecast']-entry['actual_first'], atol=1e-9, rtol=1e-12):
                return None
        return {key: (_month(entry[key]) if key == 'target_period' else entry[key]) for key in (
            'target_period', 'forecast_date', 'emitted_at', 'record_id', 'release_date',
            'actual_first', 'ols_forecast', 'ridge_forecast', 'ols_error', 'ridge_error')}
    except (KeyError, ValueError, TypeError, OverflowError):
        return None


def _valid_receipt(record, cutoff):
    try:
        return (isinstance(record, dict) and record.get('system') == 'labor_payrolls'
                and record.get('provenance') == 'observed_run'
                and _timing(record['target_period'], record['run_date'], record['emitted_at'], record['record_id'], cutoff))
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def build_history(records, outcomes, as_of, previous=None):
    """One latest eligible paired forecast per target, scored against first release.

    Existing validated target scores are frozen: neither a newer daily receipt nor
    later outcome revisions replace them. Prior entries are considered in order;
    the first valid target entry wins. Errors use forecast minus actual.
    """
    cutoff = _cutoff(as_of)
    frozen = {}
    for entry in previous or []:
        valid = _validated_previous(entry, cutoff)
        if valid is not None:
            frozen.setdefault(valid['target_period'], valid)
    frame = outcomes.copy() if isinstance(outcomes, pd.DataFrame) else pd.DataFrame(outcomes)
    if not frame.empty:
        if 'target' in frame:
            frame = frame[frame.target == 'nfp'].copy()
        frame['target_period'] = frame.target_period.map(_month)
        if frame.duplicated('target_period').any():
            raise ValueError('Duplicate payroll outcome target periods')
    eligible_outcomes = {}
    for _, outcome in frame.iterrows():
        try:
            if _finite(outcome['actual_first']) and _day(outcome['release_date']) < cutoff.date():
                eligible_outcomes[outcome['target_period']] = outcome
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    latest_receipts = {}
    for record in records:
        if not _valid_receipt(record, cutoff):
            continue
        target = _month(record['target_period'])
        if target in frozen or target not in eligible_outcomes:
            continue
        outcome = eligible_outcomes[target]
        try:
            if not _timing(target, record['run_date'], record['emitted_at'], record['record_id'], cutoff, outcome['release_date']):
                continue
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        key = (pd.Timestamp(record['emitted_at']), record['record_id'])
        if target not in latest_receipts or key > latest_receipts[target][0]:
            latest_receipts[target] = (key, record)
    # Select the final eligible receipt before checking its component availability.
    # A failed final pair must not silently fall back to an earlier, easier date.
    for target, (_, record) in latest_receipts.items():
        outcome = eligible_outcomes[target]
        try:
            values = record['signal']['components']['nfp_ensemble']
            if not all(_finite(values[k]) for k in ('ols', 'ridge')):
                continue
            actual = float(outcome['actual_first'])
            if not all(np.isfinite(float(values[k])-actual) for k in ('ols', 'ridge')):
                continue
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        frozen[target] = dict(target_period=target, forecast_date=record['run_date'],
            emitted_at=record['emitted_at'], record_id=record['record_id'],
            release_date=str(outcome['release_date']), actual_first=actual,
            ols_forecast=float(values['ols']), ridge_forecast=float(values['ridge']),
            ols_error=float(values['ols'])-actual, ridge_error=float(values['ridge'])-actual)
    return [frozen[target] for target in sorted(frozen)]


def refresh_history(model, as_of, archive_root=ARCHIVE_ROOT, vintage_path=PAYEMS_CACHE):
    """Refresh from local receipts and cached PAYEMS releases; never fetch network."""
    cutoff = _cutoff(as_of)
    warnings, records, previous = [], [], []
    archive_root, vintage_path = Path(archive_root), Path(vintage_path)
    archive_available = (archive_root / 'records').exists()
    if archive_available:
        try:
            records = list(iter_records(archive_root, system='labor_payrolls'))
        except (OSError, ValueError, KeyError, TypeError):
            warnings.append('Payroll forecast archive could not be validated; retaining valid dated history')
    observed = sorted((r for r in records if _valid_receipt(r, cutoff)),
                      key=lambda r: (pd.Timestamp(r['emitted_at']), r['record_id']))
    for record in observed:
        runtime = record.get('runtime')
        embedded = runtime.get('nfp_learning_history', []) if isinstance(runtime, dict) else []
        if not isinstance(embedded, list):
            continue
        receipt_cutoff = _cutoff(pd.Timestamp(record['emitted_at']))
        previous.extend(valid for entry in embedded if (valid := _validated_previous(entry, receipt_cutoff)) is not None)
    stored = getattr(model, 'learning_history', [])
    if isinstance(stored, list):
        previous.extend(stored)
    outcomes = pd.DataFrame()
    if not vintage_path.is_file():
        warnings.append('PAYEMS vintage cache is absent; retaining valid dated history')
    else:
        try:
            outcomes = release_table(read_cache(vintage_path, 'PAYEMS'), 'nfp', str(cutoff.date()), start='1900-01-01')
        except (OSError, ValueError, KeyError, TypeError, ImportError):
            warnings.append('PAYEMS vintage cache could not be scored; retaining valid dated history')
    prior = build_history([], [], cutoff, previous)
    try:
        history = build_history(records, outcomes, cutoff, prior)
    except ValueError:
        warnings.append('Duplicate payroll outcomes rejected; retaining valid dated history')
        history = prior
    model.set_learning_history(history)
    return dict(status='degraded' if warnings else 'ready' if history else 'awaiting_paired_outcomes',
                archive_available=archive_available, archive_records=len(records),
                eligible_receipts=len(observed), scored_targets=len(history), new_targets=len(history)-len(prior),
                preserved_targets=len(prior), warnings=warnings)
