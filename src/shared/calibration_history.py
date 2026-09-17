"""Versioned state and observed errors, separate from legacy calibration stores.

Exact state compatibility is deliberately conservative. Recorded availability is
wall-clock time, never the historical training cutoff or requested run date.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.forecast_archive import _json_bytes, _put_immutable, snapshot_files, code_identity
from shared.scorecards import period_start, _horizon

TARGETS = {'gdp': 'gdp', 'labor_payrolls': 'nfp',
           'labor_unemployment': 'unemployment', 'labor_claims': 'icsa'}


def utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError('Availability requires a timezone-aware timestamp')
    return stamp.tz_convert('UTC')


def record_refit_version(system, model_path, *, kind, metadata=None, now=None):
    """Call only after a successful fit and save; retain immutable receipt history."""
    path = Path(model_path)
    stamp = utc(now or datetime.now(timezone.utc)).isoformat()
    snapshots = snapshot_files({'model': path}, blob_root=path.parent/'forecast_archive_blobs')
    if snapshots['model']['status'] != 'captured':
        raise ValueError('Cannot receipt a missing model')
    payload = {'schema': 'model-refit-version/1', 'system': system, 'kind': kind,
               'available_at': stamp, 'snapshots': snapshots, 'code': code_identity(),
               'metadata': metadata or {}}
    digest = hashlib.sha256(_json_bytes(payload)).hexdigest()
    payload['version_id'] = digest
    data = _json_bytes(payload)
    _put_immutable(path.parent/'refit_versions'/system/f'{digest}.json', data)
    # Latest is an index only. Forecast snapshots retain the exact receipt used.
    from shared.calibration_state import atomic_json
    atomic_json(path.parent/'refit_versions'/f'{system}.json', payload)
    return payload


def forecast_contract(system, snapshots, code):
    """Version the captured model/calibration/config inputs without certifying fits."""
    selected = {k: v.get('sha256') for k, v in snapshots.items()
                if k == 'model' or 'calibration' in k or 'config' in k or 'isotonic' in k}
    if not selected.get('model') or not code.get('source_sha256'):
        return {'status': 'unversioned'}
    payload = {'system': system, 'states': selected, 'source_sha256': code['source_sha256']}
    return {'status': 'versioned', 'compatibility_id': hashlib.sha256(_json_bytes(payload)).hexdigest(),
            'states': selected, 'policy': 'exact_model_calibration_config_code',
            'historical_availability': 'only_this_observed_receipt'}


def outcome_index(outcomes):
    index = {}
    for row in outcomes.to_dict('records'):
        key = (row['target'], period_start(row['target_period'], row['target']).isoformat())
        if key in index:
            raise ValueError('Duplicate first-release outcome')
        index[key] = row
    return index


def pair_errors(records, outcomes, as_of):
    """Latest eligible daily receipt per target; timestamp-aware when available.

    Date-only releases become usable the following NY day. No claim about an
    intraday release time is fabricated, and same-day forecasts are excluded.
    """
    cutoff = utc(as_of); indexed = outcome_index(outcomes); chosen = {}; excluded = {}
    def reject(reason): excluded[reason] = excluded.get(reason, 0) + 1
    for record in records:
        if record.get('system') not in TARGETS: continue
        contract = record.get('calibration_contract', {})
        if record.get('provenance') != 'observed_run' or contract.get('status') != 'versioned':
            reject('not_observed_and_versioned'); continue
        emitted = utc(record['emitted_at']); day = emitted.tz_convert('America/New_York').date()
        if str(day) != record['run_date'] or emitted > cutoff:
            reject('invalid_or_future_emission'); continue
        target = TARGETS[record['system']]
        period = record['target_period']
        if target == 'icsa' and '-W' in period:
            from datetime import date
            y, w = period.split('-W'); period = date.fromisocalendar(int(y), int(w), 6)
        period = period_start(period, target).isoformat()
        actual = indexed.get((target, period))
        if actual is None: reject('missing_outcome'); continue
        release_day = pd.Timestamp(actual['release_date']).date()
        if pd.notna(actual.get('release_at')):
            release = utc(actual['release_at']); available = release
            prerelease = emitted < release
        else:
            available = pd.Timestamp(release_day).tz_localize('America/New_York') + pd.DateOffset(days=1)
            prerelease = day < release_day
        if not prerelease: reject('post_release_or_same_day_unverified'); continue
        if available > cutoff: reject('outcome_not_yet_available'); continue
        forecast = record['signal'].get('point_estimate'); value = actual.get('actual_first')
        if forecast is None or value is None or not np.isfinite([forecast, value]).all():
            reject('nonfinite'); continue
        days = (release_day - day).days
        row = {'record_id': record['record_id'], 'target': target, 'target_period': period,
               'forecast_date': str(day), 'emitted_at': emitted.isoformat(),
               'release_available_at': available.isoformat(), 'compatibility_id': contract['compatibility_id'],
               'horizon_days': days, 'horizon': _horizon(days) if days else 'intraday_prerelease',
               'forecast': float(forecast), 'actual_first': float(value), 'error': float(value-forecast),
               'outcome_source': {k: actual[k] for k in ('source', 'source_sha256', 'source_receipt_status')
                                  if k in actual and pd.notna(actual[k])}}
        key = (target, period, str(day))
        if key not in chosen or (row['emitted_at'],row['record_id']) > (chosen[key]['emitted_at'],chosen[key]['record_id']):
            chosen[key] = row
    return list(chosen.values()), excluded


def ingest_errors(records, outcomes, *, as_of, path, recorded_at=None):
    """Idempotent observation ledger; never mutate legacy stores or fit calibrators."""
    rows, excluded = pair_errors(records, outcomes, as_of)
    path = Path(path)
    previous = json.loads(path.read_text()) if path.exists() else {'schema':'observed-errors/1','rows':[]}
    existing = {r['record_id']: r for r in previous['rows']}
    conflicts = 0
    now = utc(recorded_at or datetime.now(timezone.utc))
    for row in rows:
        prior = existing.get(row['record_id'])
        if prior:
            # A changed first-release label requires an explicit repair, not overwrite.
            if any(prior.get(k) != v for k,v in row.items() if k != 'outcome_source'): conflicts += 1
            continue
        row['recorded_at'] = now.isoformat()
        existing[row['record_id']] = row
    payload = {'schema':'observed-errors/1','rows':sorted(existing.values(),key=lambda r:(r['emitted_at'],r['record_id']))}
    from shared.calibration_state import atomic_json
    atomic_json(path, payload)
    return {'n_errors':len(existing),'n_eligible_daily_receipts':len(rows),'excluded':excluded,
            'label_conflicts':conflicts,'policy':'shadow_only_exact_version_and_horizon'}


def compatible_errors(path, compatibility_id, target, horizon_days, as_of):
    """Strict availability/version/horizon selection, with one row per period."""
    cutoff=utc(as_of); rows=json.loads(Path(path).read_text())['rows']; selected={}
    for row in rows:
        if (row['compatibility_id'] != compatibility_id or row['target'] != target
                or row['horizon_days'] != horizon_days
                or utc(row['recorded_at']) >= cutoff or utc(row['release_available_at']) >= cutoff): continue
        key=row['target_period']
        if key not in selected or (row['emitted_at'],row['record_id']) > (selected[key]['emitted_at'],selected[key]['record_id']): selected[key]=row
    return pd.DataFrame(selected.values())
