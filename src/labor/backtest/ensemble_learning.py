"""Paired release-vintage NFP ensemble-learning experiment.

Learning selects the last prerelease grid forecast within each target month.
Its paired errors enter weights only after the outcome's release day. No outcome or same-day release can
enter its own forecast weights. Point scores only: existing calibration is not
vintage/horizon-specific and is deliberately not reused.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.vintage import read_cache
from fed.data import asof_series
from labor.backtest.release_vintage_replay import monthly_snapshot
from labor.models.ensemble_model import EnsembleNFPModel
from labor.models.model_registry import build_target_configs
from labor.training import fit_available
from shared.paths import BACKTEST_DIR


def inverse_mse_weights(pairs: pd.DataFrame, cutoff, window=12) -> tuple[float, float, pd.DataFrame]:
    if window < 1:
        raise ValueError('window must be positive')
    known = pairs[(pd.to_datetime(pairs.release_date) < pd.Timestamp(cutoff)) &
                  (pd.to_datetime(pairs.forecast_date) < pd.to_datetime(pairs.release_date))].copy()
    known = known[np.isfinite(known[['ols', 'ridge', 'actual_first']]).all(axis=1)]
    if known.target_period.duplicated().any():
        raise ValueError('Learning pairs must contain at most one forecast per target period')
    known = known.sort_values(['release_date', 'target_period']).tail(window)
    if len(known) < window:
        return .5, .5, known
    ols = float(((known.ols-known.actual_first)**2).mean())
    ridge = float(((known.ridge-known.actual_first)**2).mean())
    if ols == ridge == 0:
        return .5, .5, known
    # Equivalent inverse-MSE weighting, stable even when one error is zero.
    return ridge/(ols+ridge), ols/(ols+ridge), known


def payroll_baselines(frame: pd.DataFrame, cutoff, target_period) -> dict:
    levels = asof_series(frame, pd.Timestamp(cutoff)).asfreq('MS')
    changes = levels.diff().loc[levels.index < pd.Timestamp(target_period)].dropna()
    if changes.empty:
        return {'last_known': np.nan, 'mean_3m': np.nan}
    last = changes.index.max()
    # Exactly three reference months, never three arbitrary nonmissing rows.
    recent = changes.reindex(pd.date_range(last-pd.DateOffset(months=2), last, freq='MS'))
    return {'last_known': float(changes.iloc[-1]),
            'mean_3m': float(recent.mean()) if recent.notna().all() else np.nan}


def component_replay(frames, outcomes, start='2019-01-01', horizons=(28, 14, 7, 1)):
    config = build_target_configs()['nfp']
    rows = []
    selected = outcomes[(outcomes.target == 'nfp') & (outcomes.target_period >= start)]
    for obs in selected.itertuples():
        release, period = pd.Timestamp(obs.release_date), pd.Timestamp(obs.target_period)
        for horizon in horizons:
            cutoff = release-pd.Timedelta(days=horizon)
            monthly = monthly_snapshot(frames, cutoff)
            model = EnsembleNFPModel(config)
            with contextlib.redirect_stdout(io.StringIO()):
                fitted = fit_available(model, monthly, cutoff)
            predictions = model.forecast_components(monthly, period) if fitted else {'ols': np.nan, 'ridge': np.nan}
            status = {}
            for name, child in [('ols', model.ols_model), ('ridge', model.ridge_model)]:
                status[name] = ('fallback' if child._using_fallback else
                                ('ok' if np.isfinite(predictions[name]) else 'unavailable'))
                if status[name] != 'ok':
                    predictions[name] = np.nan
            rows.append(dict(target='nfp', target_period=obs.target_period,
                forecast_date=str(cutoff.date()), release_date=obs.release_date,
                days_to_release=horizon, actual_first=obs.actual_first,
                actual_revised=obs.actual_revised, **predictions,
                **payroll_baselines(frames['PAYEMS'], cutoff, period),
                ols_status=status['ols'], ridge_status=status['ridge'],
                provenance='release_vintage_refit'))
    return pd.DataFrame(rows)


def compare(components: pd.DataFrame, window=12) -> pd.DataFrame:
    """Last target-month grid forecast, matching current production target selection."""
    if components.duplicated(['target_period', 'forecast_date']).any():
        raise ValueError('Duplicate component forecast rows')
    same_month = (pd.to_datetime(components.forecast_date).dt.to_period('M') ==
                  pd.to_datetime(components.target_period).dt.to_period('M'))
    eligible = components[same_month & (components.days_to_release > 0)]
    # Choose the final expected target-month date before checking finiteness:
    # missing pairs must not backtrack to a more convenient earlier forecast.
    pairs = eligible.sort_values('forecast_date').groupby('target_period').tail(1)
    if pairs.target_period.duplicated().any():
        raise ValueError('Duplicate learning target periods')
    rows = []
    for row in components.itertuples():
        w_ols, w_ridge, known = inverse_mse_weights(pairs, row.forecast_date, window)
        both = np.isfinite(row.ols) and np.isfinite(row.ridge)
        forecasts = {'ols': row.ols, 'ridge': row.ridge,
                     'equal': .5*(row.ols+row.ridge) if both else np.nan,
                     'adaptive': w_ols*row.ols+w_ridge*row.ridge if both else np.nan,
                     'last_known': row.last_known, 'mean_3m': row.mean_3m}
        for name, forecast in forecasts.items():
            rows.append(dict(target='nfp', target_period=row.target_period,
                forecast_date=row.forecast_date, release_date=row.release_date,
                days_to_release=row.days_to_release, model=name, forecast=forecast,
                production_eligible=(pd.Timestamp(row.forecast_date).to_period('M') == pd.Timestamp(row.target_period).to_period('M')),
                actual_first=row.actual_first, actual_revised=row.actual_revised,
                ols_weight=w_ols if name == 'adaptive' else (.5 if name == 'equal' else np.nan),
                learning_pairs=len(known), learning_last_release=known.release_date.max() if len(known) else None,
                learning_target_periods=json.dumps(known.target_period.tolist()),
                provenance='release_vintage_refit; strictly prior first-release paired outcomes'))
    return pd.DataFrame(rows)


def metrics(errors):
    errors = pd.to_numeric(errors, errors='coerce')
    errors = errors[np.isfinite(errors)]
    return {'n': len(errors), 'mae': float(errors.abs().mean()) if len(errors) else None,
            'rmse': float(np.sqrt((errors**2).mean())) if len(errors) else None,
            'bias': float(errors.mean()) if len(errors) else None}


def summarize(predictions, score_start='2023-01-01'):
    keys = ['target_period', 'forecast_date']
    rows = predictions[predictions.target_period >= score_start]
    covid = rows.target_period.between('2020-03-01', '2020-06-01')
    development = predictions[predictions.target_period < '2023-01-01']
    dev_covid = development.target_period.between('2020-03-01', '2020-06-01')
    samples = {'development_2019_2022_stress_all': development,
               'development_2019_2022_ex_covid': development[~dev_covid],
               'all': rows, 'ex_covid': rows[~covid],
               'since_2023': rows[rows.target_period >= '2023-01-01'],
               'since_2025': rows[rows.target_period >= '2025-01-01'],
               'production_eligible': rows[rows.production_eligible],
               'production_eligible_since_2025': rows[rows.production_eligible & (rows.target_period >= '2025-01-01')]}
    result = {}
    for label, part in samples.items():
        common = part.pivot(index=keys, columns='model', values='forecast').dropna().index
        result[label] = {'adaptive_warmup_dates': int(((part.model == 'adaptive') & (part.learning_pairs < 12)).sum()),
                         'n_expected_dates': part[keys].drop_duplicates().shape[0],
                         'n_common_all_models': len(common), 'models': {}}
        for name, model in part.groupby('model'):
            shared = model.set_index(keys).loc[common].reset_index()
            result[label]['models'][name] = {
                'available_first': metrics(model.forecast-model.actual_first),
                'common_first': metrics(shared.forecast-shared.actual_first),
                'common_revised': metrics(shared.forecast-shared.actual_revised),
                'horizons': {str(h): metrics(p.forecast-p.actual_first) for h, p in shared.groupby('days_to_release')}}
    return result


def paired_month_bootstrap(predictions, candidate, production_only=False, start='2023-01-01',
                           end=None, exclude_covid=False, draws=5000, seed=42):
    part = predictions[predictions.target_period >= start]
    if end is not None:
        part = part[part.target_period < end]
    if production_only:
        part = part[part.production_eligible]
    if exclude_covid:
        part = part[~part.target_period.between('2020-03-01', '2020-06-01')]
    keys = ['target_period', 'forecast_date']
    left = part[part.model == 'equal'][keys+['forecast', 'actual_first']]
    right = part[part.model == candidate][keys+['forecast', 'actual_first', 'learning_pairs']]
    paired = left.merge(right, on=keys, suffixes=('_equal', '_candidate'), validate='one_to_one')
    expected = len(paired)
    paired = paired[np.isfinite(paired[['forecast_equal', 'forecast_candidate', 'actual_first_equal', 'actual_first_candidate']]).all(axis=1)].copy()
    paired['delta'] = ((paired.forecast_candidate-paired.actual_first_candidate).abs()
                       -(paired.forecast_equal-paired.actual_first_equal).abs())
    clusters = paired.groupby('target_period').delta.agg(['sum', 'count'])
    result = {'n_expected_dates': expected, 'n_common_dates': len(paired), 'months': len(clusters),
              'warmup_dates': int((paired.learning_pairs < 12).sum()), 'draws': draws, 'seed': seed,
              'mae_change_candidate_minus_equal': None, 'descriptive_90pct_interval': None,
              'descriptive_95pct_interval': None,
              'limitation': 'Date-weighted MAE, month clusters; no adjustment for candidate selection or dependence across months.'}
    if len(clusters):
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(clusters), (draws, len(clusters)))
        changes = clusters['sum'].to_numpy()[indices].sum(axis=1)/clusters['count'].to_numpy()[indices].sum(axis=1)
        result.update(mae_change_candidate_minus_equal=float(paired.delta.mean()),
                      descriptive_90pct_interval=np.quantile(changes, [.05, .95]).tolist(),
                      descriptive_95pct_interval=np.quantile(changes, [.025, .975]).tolist())
    return result


def bootstrap_report(predictions):
    samples = {'since_2023_all': {}, 'since_2023_production_eligible': {'production_only': True},
               'since_2025_all': {'start': '2025-01-01'},
               'since_2025_production_eligible': {'start': '2025-01-01', 'production_only': True},
               'development_2019_2022_stress_all': {'start': '2019-01-01', 'end': '2023-01-01'},
               'development_2019_2022_ex_covid': {'start': '2019-01-01', 'end': '2023-01-01', 'exclude_covid': True}}
    return {sample: {candidate: paired_month_bootstrap(predictions, candidate, **kwargs)
                     for candidate in ('adaptive', 'mean_3m')} for sample, kwargs in samples.items()}


def run(source: Path, output: Path, start='2019-01-01', score_start='2023-01-01'):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source/'replay_manifest.json').read_text())
    frames, hashes = {}, {}
    for sid, info in manifest['reproducibility']['raw_vintages'].items():
        path = source/info['snapshot_path']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != info['sha256']:
            raise ValueError(f'Vintage snapshot checksum mismatch: {sid}')
        frames[sid] = read_cache(path,sid)
        hashes[sid] = digest
    outcomes = pd.read_csv(source/'outcomes.csv')
    components = component_replay(frames, outcomes, start)
    predictions = compare(components)
    components.to_csv(output/'components.csv', index=False)
    predictions.to_csv(output/'predictions.csv', index=False)
    summary = {'policy': 'Paired trailing12 inverse MSE using first-release outcomes strictly before forecast date; equal until12 pairs.',
        'learning_pair_policy': 'Last grid forecast strictly before release and within target reference month; one complete pair per target', 'history_start': start, 'score_start': score_start,
        'units': 'thousands of jobs', 'raw_vintage_sha256': hashes,
        'outcomes_sha256': hashlib.sha256((source/'outcomes.csv').read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations': ['Input histories include only revisions known at each forecast date; source caches bounded by item4 snapshots.',
                       'Model refits at each cutoff, not historical production cadence.',
                       'Only last target-month grid pairs train weights; latest grid forecast often7/14days before release, not the actual final observed daily receipt.',
                       'Ex-COVID scoring excludes March–June2020 target outcomes only; historical COVID learning errors remain in trailing windows.',
                       'No calibrated intervals: prior stores are not validated for this vintage/horizon experiment.',
                       'Missing component pairs remain missing; live one-child fallback is not mixed into paired comparison.'],
        'metrics': summarize(predictions, score_start),
        'paired_month_bootstrap': bootstrap_report(predictions),
        'component_status_counts': components.groupby(['ols_status','ridge_status']).size().reset_index(name='n').to_dict('records')}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary['metrics']['since_2023'], indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=BACKTEST_DIR/'labor_release_vintages')
    parser.add_argument('--output', type=Path, default=BACKTEST_DIR/'labor_ensemble_learning')
    parser.add_argument('--history-start', default='2019-01-01')
    parser.add_argument('--score-start', default='2023-01-01')
    args = parser.parse_args()
    run(args.source, args.output, args.history_start, args.score_start)
