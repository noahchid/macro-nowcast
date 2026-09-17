"""Release-vintage labor replay at fixed days before each observed release.

Monthly models use configured bridge/ensemble predictors reconstructed from
ALFRED. Models refit at every historical cutoff; this is a model diagnostic,
not an exact replay of historical production refit cadence or calibration.
Weekly claims provides vintage AR1 and last-known baselines only.
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import hashlib
import shutil
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from fed.data import asof_series, fetch_vintages
from labor.data.fred_fetcher import _collect_fred_series, _load_config, apply_target_transforms
from labor.data.release_outcomes import SERIES, build_outcomes
from labor.data.transforms import compute_all_transforms
from labor.models.model_registry import build_target_configs
from labor.models.bridge_model import BridgeModel
from labor.models.ensemble_model import EnsembleNFPModel
from labor.training import fit_available
from shared.paths import ROOT
from shared.vintage import cache_receipt


def monthly_snapshot(frames: dict[str, pd.DataFrame], cutoff: pd.Timestamp) -> pd.DataFrame:
    """Only releases strictly before cutoff, including all history revisions then known."""
    specs = _collect_fred_series(_load_config())
    values = {}
    for name, sid in specs.items():
        if name == 'icsa':
            continue
        if sid not in frames:
            raise ValueError(f'Missing required predictor vintage history: {sid}')
        values[name] = asof_series(frames[sid], cutoff).resample('MS').last()
    for name, sid in [('icsa_monthly_avg', 'ICSA'), ('ccsa_monthly_avg', 'CCSA')]:
        values[name] = asof_series(frames[sid], cutoff).resample('MS').mean()
    frame = pd.DataFrame(values).sort_index().asfreq('MS')
    return compute_all_transforms(apply_target_transforms(frame))


def vintage_baselines(frame: pd.DataFrame, target: str, period: pd.Timestamp,
                      cutoff: pd.Timestamp) -> dict:
    series = asof_series(frame, cutoff)
    if target == 'nfp':
        series = series.asfreq('MS').diff()
    series = series[series.index < period].dropna()
    if series.empty:
        return {}
    last = float(series.iloc[-1])
    # Calendar-regular training pairs; don't collapse missing periods into lag 1.
    frequency = 'W-SAT' if target == 'icsa' else 'MS'
    series = series.asfreq(frequency)
    pairs = pd.concat([series.shift(1).rename('lag'), series.rename('actual')], axis=1).dropna()
    pairs = pairs.loc['2010-01-01':]
    result = {'last_known': last}
    if len(pairs) < 26:
        return result
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(pairs)), pairs.lag]), pairs.actual, rcond=None)[0]
    steps = (int((period - series.index.max()).days / 7) if target == 'icsa'
             else (period.year - series.index.max().year) * 12 + period.month - series.index.max().month)
    prediction = last
    for _ in range(max(1, steps)):
        prediction = float(beta[0] + beta[1] * prediction)
    result['ar1'] = prediction
    return result


def replay(frames: dict[str, pd.DataFrame], outcomes: pd.DataFrame,
           start: str = '2023-01-01', horizons=(28, 14, 7, 1)) -> tuple[pd.DataFrame, pd.DataFrame]:
    configs = build_target_configs()
    rows, audit = [], []
    selected = outcomes[pd.to_datetime(outcomes.target_period) >= pd.Timestamp(start)]
    snapshots = {}
    for obs in selected.itertuples():
        period, release = pd.Timestamp(obs.target_period), pd.Timestamp(obs.release_date)
        for days in horizons:
            cutoff = release - pd.Timedelta(days=days)
            base = dict(system='labor', target=obs.target, target_period=obs.target_period,
                        forecast_date=str(cutoff.date()), ci_lower=np.nan, ci_upper=np.nan)
            for name, forecast in vintage_baselines(frames[SERIES[obs.target][0]], obs.target, period, cutoff).items():
                rows.append(dict(base, model=f'vintage_{name}', forecast=forecast,
                                 provenance='release_vintage_baseline'))
            if obs.target == 'icsa':
                continue
            if cutoff not in snapshots:
                snapshots[cutoff] = monthly_snapshot(frames, cutoff)
            monthly = snapshots[cutoff]
            model = EnsembleNFPModel(configs['nfp']) if obs.target == 'nfp' else BridgeModel(configs['unemployment'])
            # Same target release may contain predictors dated target month; the
            # strict cutoff above excludes those, preserving the true ragged edge.
            with contextlib.redirect_stdout(io.StringIO()):
                fitted = fit_available(model, monthly, as_of=cutoff)
            forecast = model.forecast_one(monthly, period) if fitted else np.nan
            children = [model.ols_model, model.ridge_model] if obs.target == 'nfp' else [model]
            fallback = any(child._using_fallback for child in children)
            status = 'fit_failed' if not fitted else ('fallback' if fallback else ('ok' if np.isfinite(forecast) else 'missing_features'))
            # Never label an AR fallback as a configured bridge model.
            rows.append(dict(base, model='configured_monthly_vintage',
                             forecast=float(forecast) if status == 'ok' else np.nan,
                             provenance='release_vintage_refit'))
            audit.append(dict(target=obs.target, target_period=obs.target_period,
                              forecast_date=str(cutoff.date()), days_to_release=days,
                              status=status, feature_audit=json.dumps(
                                  [getattr(child, 'last_feature_audit', {}) for child in children], default=str)))
    return pd.DataFrame(rows), pd.DataFrame(audit)


def snapshot_manifest(output: Path, cache_paths: dict[str, Path]) -> dict:
    """Keep content-addressed local input snapshots and hash all replay dependencies."""
    def preserve(path: Path, category: str) -> dict:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        destination = output / 'inputs' / category / f'{path.stem}_{digest}{path.suffix}'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(path, destination)
        if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Input snapshot checksum mismatch: {destination.name}')
        return {'sha256': digest, 'source_path': str(path.relative_to(ROOT))
                if path.is_relative_to(ROOT) else str(path),
                'snapshot_path': str(destination.relative_to(output))}
    code_paths = [ROOT / relative for relative in [
        'src/fed/data.py', 'src/shared/paths.py', 'src/shared/vintage.py', 'src/labor/training.py',
        'src/labor/data/release_outcomes.py', 'src/labor/data/fred_fetcher.py',
        'src/labor/data/transforms.py', 'src/labor/backtest/release_vintage_replay.py']]
    code_paths.extend(sorted((ROOT/'src/labor/models').glob('*.py')))
    return {
        'raw_vintages': {sid: {**preserve(path, 'vintages'), 'retrieval_receipt': cache_receipt(path, sid)}
                         for sid, path in sorted(cache_paths.items())},
        'configuration': preserve(ROOT/'src/labor/config/targets.yaml', 'configuration'),
        'source_code': {str(path.relative_to(ROOT)): preserve(path, 'source') for path in code_paths},
        'dependencies': {name: version(name) for name in ('numpy', 'pandas', 'statsmodels', 'scikit-learn')},
    }


def run(output: Path, as_of: str, start: str = '2023-01-01', refresh_vintages: bool = False):
    output.mkdir(parents=True, exist_ok=True)
    ids = set(_collect_fred_series(_load_config()).values()) | {'CCSA'}
    folder = ROOT/'data/processed/fed_vintages'
    cache_paths = {sid: folder/f'{sid}.parquet' for sid in sorted(ids)}
    frames = {sid: fetch_vintages(sid, path, as_of, refresh=refresh_vintages)
              for sid, path in cache_paths.items()}
    reproducibility = snapshot_manifest(output, cache_paths)
    outcomes = build_outcomes(output, as_of, vintage_frames=frames)
    forecasts, audit = replay(frames, outcomes, start)
    forecasts.to_csv(output/'vintage_forecasts.csv', index=False)
    configured = forecasts.model.eq('configured_monthly_vintage')
    forecasts[configured].to_csv(output/'model_forecasts.csv', index=False)
    forecasts[~configured].to_csv(output/'forecasts.csv', index=False)
    audit.to_csv(output/'vintage_forecast_audit.csv', index=False)
    summary = {'reproducibility': reproducibility, 'refresh_vintages': refresh_vintages, 'as_of': as_of, 'start': start, 'horizons_days_before_release': [28,14,7,1],
               'cutoff_policy': 'realtime_start strictly before forecast date; same-day releases excluded',
               'coverage': audit.groupby(['target','status']).size().reset_index(name='n').to_dict('records'),
               'limitations': ['Monthly models refit at each cutoff; not archived production forecasts.',
                              'No calibrated intervals: existing OOS stores use revised inputs.',
                              'Claims vintage replay supplies AR1/last-known baselines only.',
                              'Revised outcomes are latest cached vintage available by as_of, not final.'],
               'vintage_cache': {sid: {'rows': len(f), 'latest_realtime_start': str(f.realtime_start.max().date()),
                                       'latest_observation': str(f.date.max().date())} for sid, f in frames.items()}}
    (output/'replay_manifest.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', required=True)
    parser.add_argument('--start', default='2023-01-01')
    parser.add_argument('--output', type=Path, default=ROOT/'results/backtest/labor_release_vintages')
    parser.add_argument('--refresh-vintages', action='store_true',
                        help='Explicitly refresh all ALFRED caches; default reuses existing pulls.')
    args = parser.parse_args()
    run(args.output, args.as_of, args.start, args.refresh_vintages)
