"""Refit receipts separate successful model fitting from routine data refresh."""
from __future__ import annotations

import hashlib
import dataclasses
import json
import os
import pickle
import tempfile
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT, DATA_PROC

SCHEMA = 2


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _day(as_of=None):
    stamp = pd.Timestamp.now(tz='America/New_York') if as_of is None else pd.Timestamp(as_of)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert('America/New_York').tz_localize(None)
    if pd.isna(stamp):
        raise ValueError('Invalid refit date')
    return stamp.normalize()


def _selected_items(config):
    """Mirror inflation registry's v2-spec selection without constructing models."""
    items = dict(config.get('items', {}))
    for key in [key for key in items if key.endswith('_v2')]:
        spec = items.pop(key)
        base = key[:-3]
        if config.get('meta', {}).get(f'{base}_model_version', 'v1') == 'v2':
            items[base] = spec
    return items


def target_fingerprint(system, frame, config, as_of):
    """Hash finite completed target levels, excluding daily/weekly predictor proxies."""
    if frame is None or frame.empty:
        return None
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index)
    frame = frame[frame.index < _day(as_of).to_period('M').start_time].sort_index()
    if frame.index.duplicated().any():
        raise ValueError('Duplicate monthly target dates')
    if system == 'labor':
        columns = []
        for key, value in config.get('targets', {}).items():
            if value.get('frequency') != 'monthly':
                continue
            level = value.get('fred_id', '').lower() + '_level'
            columns.append(level if level in frame else key)
    elif system == 'inflation':
        columns = ['cpi', 'core_cpi', 'cpi_shelter']
        columns += [v['target_col'].removesuffix('_yoy') if v.get('target_col', '').endswith('_yoy') else key
                    for key, v in _selected_items(config).items() if v.get('fred_id') and v['fred_id'] != 'residual']
        for item in _selected_items(config).values():
            residual = item.get('residual', {})
            levels = [residual.get('parent')] + [s.get('col') for s in residual.get('siblings', [])]
            columns += [col.removesuffix('_yoy') for col in levels if col]
    else:
        raise ValueError(f'Unsupported refit policy system: {system}')
    history = {}
    for col in sorted(set(columns)):
        if col not in frame:
            history[col] = None
            continue
        values = pd.to_numeric(frame[col], errors='coerce')
        values = values[np.isfinite(values)]
        history[col] = [(str(day.date()), float(value)) for day, value in values.items()]
    if not history or not any(value for value in history.values()):
        return None
    return _digest(history)


def source_fingerprint(system, root=ROOT):
    """Include fitting/data/calibration code and configuration, not reports/artifacts."""
    root = Path(root)
    paths = list((root/'src'/system/'config').glob('*.yaml'))
    for folder in ('models', 'data', 'nowcast'):
        paths += list((root/'src'/system/folder).rglob('*.py'))
    paths += [root/'src'/system/name for name in ('monthly_update.py', 'training.py', 'ensemble_history.py')]
    paths += [root/'src/shared'/name for name in ('fred.py', 'model_io.py', 'calibration.py', 'ridge_fit.py', 'forecast_archive.py')]
    paths += [root/'src/runner/refit.py', root/'src/runner/refit_policy.py', root/'constraints.txt', root/'pyproject.toml']
    runtime = {'python': '.'.join(map(str, sys.version_info[:3]))}
    for package in ('numpy', 'pandas', 'scikit-learn', 'statsmodels'):
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            runtime[package] = 'missing'
    return _digest({'files': {str(p.relative_to(root)): _sha(p) for p in sorted(set(paths)) if p.is_file()}, 'runtime': runtime})


def bundle_health(system, path):
    """Inspect trusted local fitted bundle structure and finite model parameters."""
    try:
        with Path(path).open('rb') as handle:
            bundle = pickle.load(handle)
        if not isinstance(bundle, dict):
            return False
        if system == 'inflation' and 'version' in bundle:
            from inflation.nowcast.model_io import MODEL_VERSION
            if bundle['version'] != MODEL_VERSION:
                return False
            bundle = bundle.get('models')
            if not isinstance(bundle, dict):
                return False
        def fitted(model):
            fit = getattr(model, 'model', None)
            if fit is None:
                return False
            params = getattr(fit, 'params', getattr(fit, 'coef_', getattr(fit, 'coefs', None)))
            if params is None:
                return False
            values = np.asarray(params, dtype=float)
            intercept = getattr(fit, 'intercept', getattr(fit, 'intercept_', 0.0))
            if hasattr(fit, 'coefs') and getattr(fit, '_model', None) is None:
                return False
            return bool(values.size and np.isfinite(values).all() and np.isfinite(intercept).all())
        if system == 'labor':
            nfp = bundle.get('nfp_model')
            # Claims has its own weekly refit and daily recovery. Its absence
            # must not force the two healthy monthly bridges to refit every day.
            return (fitted(bundle.get('unemployment_model'))
                    and fitted(getattr(nfp, 'ols_model', None))
                    and fitted(getattr(nfp, 'ridge_model', None)))
        items = bundle.get('items', {})
        expected = set(_selected_items(bundle.get('config', {})))
        return bool(items) and bool(expected) and expected <= set(items) and all(fitted(items[key]) for key in expected)
    except Exception:
        return False


def _plain(value):
    if dataclasses.is_dataclass(value):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, pd.Series):
        return {'index': [str(i) for i in value.index], 'values': _plain(value.tolist())}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def monthly_core_fingerprint(path):
    """Labor fitted monthly state, excluding claims and mutable daily audit caches."""
    try:
        with Path(path).open('rb') as handle:
            bundle = pickle.load(handle)
        nfp = bundle['nfp_model']
        state = {'ensemble_window': getattr(nfp, '_window', None),
                 'ensemble_policy': getattr(nfp, 'weighting_policy', None)}
        for key, model in [('unemployment', bundle['unemployment_model']),
                           ('ols', nfp.ols_model), ('ridge', nfp.ridge_model)]:
            fit = model.model
            underlying = getattr(fit, '_model', fit)
            state[key] = {'type': type(model).__module__+'.'+type(model).__qualname__,
                          'fit_type': type(fit).__module__+'.'+type(fit).__qualname__,
                          'config': getattr(model, 'config', None),
                          'params': getattr(fit, 'params', getattr(fit, 'coefs', getattr(fit, 'coef_', None))),
                          'intercept': getattr(fit, 'intercept', getattr(fit, 'intercept_', None)),
                          'predict_coefs': getattr(underlying, 'coef_', None),
                          'predict_intercept': getattr(underlying, 'intercept_', None)}
            for attr in ('feature_cols', 'feature_version', 'residuals', 'residuals_clean',
                         'fitted_values', 'training_metadata', '_using_fallback', '_estimator'):
                state[key][attr] = getattr(model, attr, None)
        return _digest(_plain(state))
    except Exception:
        return None


def prepare_monthly_cache(system, frame=None, *, root=ROOT, data_proc=DATA_PROC):
    """Rebuild prediction inputs from cached sources without fetching or fitting."""
    root, data_proc = Path(root), Path(data_proc)
    path = data_proc/f'{system}_monthly.csv'
    macro = frame.copy() if frame is not None else pd.read_csv(path, index_col='date', parse_dates=True)
    if system == 'labor':
        from labor.data.transforms import compute_all_transforms, compute_monthly_avg
        from labor.data.fred_fetcher import apply_target_transforms, validate_macro
        config = yaml.safe_load((root/'src/labor/config/targets.yaml').read_text())
        macro = apply_target_transforms(macro, config)
        validate_macro(macro)
        weekly_path = data_proc/'weekly_hf.parquet'
        if weekly_path.exists():
            weekly = pd.read_parquet(weekly_path)
            for column in ('icsa', 'ccsa'):
                if column in weekly:
                    macro[f'{column}_monthly_avg'] = compute_monthly_avg(weekly[column])
        macro = compute_all_transforms(macro)
    elif system == 'inflation':
        from inflation.data.external_loaders import load_all_external
        from inflation.data.transforms import compute_all_residuals
        macro = load_all_external(macro, root=root)
        daily_path = data_proc/'inflation_daily_hf.parquet'
        if daily_path.exists():
            daily = pd.read_parquet(daily_path)
            for column in ('icsa', 'ccsa'):
                if column in daily and column not in macro:
                    macro[column] = daily[column].resample('MS').mean()
                    macro[f'{column}_yoy'] = macro[column].pct_change(12, fill_method=None)*100
        config = yaml.safe_load((root/'src/inflation/config/cpi_items.yaml').read_text())
        # Old cached residuals must not hide revisions to their source levels.
        residuals = [v['target_col'] for v in config.get('items', {}).values() if v.get('fred_id') == 'residual']
        macro = compute_all_residuals(macro.drop(columns=residuals, errors='ignore'), config)
    else:
        raise ValueError(f'Unsupported preparation system: {system}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.monthly-', suffix='.csv', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            macro.to_csv(handle, index_label='date')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return macro


def assess_refit(system, cadence, frame=None, *, as_of=None, force=False,
                 root=ROOT, data_proc=DATA_PROC):
    """Return an auditable decision. Unknown/missing state always requests a refit."""
    root, data_proc = Path(root), Path(data_proc)
    day = _day(as_of)
    if cadence not in ('monthly', 'quarterly'):
        raise ValueError(f'Unsupported refit cadence: {cadence}')
    period = str(day.to_period('M' if cadence == 'monthly' else 'Q'))
    config_path = root/'src'/system/'config'/('targets.yaml' if system == 'labor' else 'cpi_items.yaml')
    config = yaml.safe_load(config_path.read_text())
    if frame is None:
        monthly_path = data_proc/f'{system}_monthly.csv'
        frame = pd.read_csv(monthly_path, index_col='date', parse_dates=True) if monthly_path.exists() else None
    fingerprint = dict(targets=target_fingerprint(system, frame, config, day),
                       source=source_fingerprint(system, root), cadence=cadence, period=period)
    bundle = data_proc/f'{system}_models.pkl'
    receipt_path = data_proc/'refit_receipts'/f'{system}.json'
    reasons = []
    core_sha = monthly_core_fingerprint(bundle) if system == 'labor' and bundle.exists() else None
    if system == 'labor' and bundle.exists() and core_sha is None:
        reasons.append('unverifiable_monthly_core')
    try:
        receipt = json.loads(receipt_path.read_text())
        if (not isinstance(receipt, dict) or receipt.get('schema') != SCHEMA or receipt.get('system') != system
                or not isinstance(receipt.get('fingerprint'), dict) or not isinstance(receipt.get('fitted_as_of'), str)):
            raise ValueError('Invalid receipt')
        if _day(receipt.get('fitted_as_of')) > day:
            reasons.append('future_dated_receipt')
    except (OSError, ValueError, TypeError):
        receipt = {}
        reasons.append('missing_or_invalid_receipt')
    if force:
        reasons.append('forced')
    if fingerprint['targets'] is None:
        reasons.append('missing_target_history')
    for key, reason in [('targets','target_release_or_revision'),('source','configuration_or_code_changed'),('cadence','cadence_changed'),('period','cadence_due')]:
        if receipt and receipt.get('fingerprint', {}).get(key) != fingerprint[key]:
            reasons.append(reason)
    if not bundle.exists():
        reasons.append('missing_bundle')
    else:
        if receipt.get('bundle_sha256') != _sha(bundle):
            if system != 'labor' or core_sha is None or receipt.get('monthly_core_sha256') != core_sha:
                reasons.append('bundle_changed_or_unreceipted')
        if system == 'labor' and receipt.get('monthly_core_sha256') != core_sha:
            reasons.append('monthly_core_changed_or_unreceipted')
        if not bundle_health(system, bundle):
            reasons.append('unhealthy_bundle')
    return dict(system=system, due=bool(reasons), reasons=reasons or ['unchanged_targets_and_healthy_bundle'],
                fingerprint=fingerprint, as_of=str(day.date()),
                current_bundle_sha256=_sha(bundle) if bundle.exists() else None,
                receipt_bundle_sha256=receipt.get('bundle_sha256'), monthly_core_sha256=core_sha, bundle_path=str(bundle), receipt_path=str(receipt_path))


def record_refit(decision):
    """Publish a receipt only after refit returned and produced a healthy bundle."""
    bundle = Path(decision['bundle_path'])
    if not bundle_health(decision['system'], bundle):
        raise RuntimeError(f"{decision['system']} refit did not produce a healthy monthly model bundle")
    if decision['fingerprint']['targets'] is None:
        raise RuntimeError(f"{decision['system']} refit has no auditable completed target history")
    core_sha = monthly_core_fingerprint(bundle) if decision['system'] == 'labor' else None
    if decision['system'] == 'labor' and core_sha is None:
        raise RuntimeError('labor refit produced an unverifiable monthly core')
    receipt = dict(schema=SCHEMA, system=decision['system'], fitted_as_of=decision['as_of'],
                   fingerprint=decision['fingerprint'], bundle_sha256=_sha(bundle),
                   monthly_core_sha256=core_sha)
    path = Path(decision['receipt_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.refit-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(receipt, handle, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return receipt
