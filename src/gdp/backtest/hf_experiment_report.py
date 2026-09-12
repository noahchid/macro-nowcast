"""Compare prespecified GDP HF policies on the identical pre-release grid."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import BACKTEST_DIR

NAMES = ('baseline', 'off', 'half', 'selective')
KEYS = ['quarter', 'ref_date']
COVID = ['2020-Q1', '2020-Q2', '2020-Q3']


def metrics(errors: pd.Series) -> dict:
    errors = pd.to_numeric(errors, errors='coerce')
    errors = errors[np.isfinite(errors)]
    return {'n': len(errors), 'mae': float(errors.abs().mean()) if len(errors) else None,
            'rmse': float(np.sqrt((errors**2).mean())) if len(errors) else None,
            'bias': float(errors.mean()) if len(errors) else None}


def intervals(frame: pd.DataFrame, lo: str, hi: str) -> dict:
    if lo not in frame or hi not in frame:
        return {'n_expected': len(frame), 'n': 0, 'invalid_bounds': 0,
                'coverage': None, 'mean_width': None}
    data = frame[[lo, hi, 'actual_advance']].apply(pd.to_numeric, errors='coerce')
    finite = np.isfinite(data).all(axis=1)
    invalid = finite & (data[lo] > data[hi])
    valid = data[finite & ~invalid]
    return {'n_expected': len(frame), 'n': len(valid), 'invalid_bounds': int(invalid.sum()),
            'coverage': float(valid.actual_advance.between(valid[lo], valid[hi]).mean()) if len(valid) else None,
            'mean_width': float((valid[hi]-valid[lo]).mean()) if len(valid) else None}


def score(frame: pd.DataFrame) -> dict:
    result = {'n_expected': len(frame), 'quarters': frame.quarter.nunique(),
              'headline': metrics(frame.nowcast-frame.actual_advance),
              'bridge': metrics(frame.bridge-frame.actual_advance),
              'bootstrap': intervals(frame, 'ci_lower', 'ci_upper'),
              'conditional': intervals(frame, 'ci_lower_cond', 'ci_upper_cond')}
    if {'bridge_components_available', 'bridge_components_expected'} <= set(frame):
        result['missing_components_dates'] = int((frame.bridge_components_available < frame.bridge_components_expected).sum())
    return result


def sample_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    noncovid = ~frame.quarter.isin(COVID)
    return {'all': frame, 'ex_covid': frame[noncovid],
            'development_ex_covid_before_2023': frame[noncovid & (frame.quarter < '2023-Q1')],
            'since_2023': frame[frame.quarter >= '2023-Q1']}


def paired_bootstrap(baseline: pd.DataFrame, candidate: pd.DataFrame,
                     column: str, draws: int = 5000, seed: int = 42) -> dict:
    """Resample quarters with replacement, preserving dates within each quarter.

    Estimates date-weighted MAE changes. This is descriptive and does not adjust
    for candidate selection, serial dependence across quarters, or revised data.
    """
    joined = baseline[KEYS+[column, 'actual_advance']].merge(
        candidate[KEYS+[column, 'actual_advance']], on=KEYS,
        suffixes=('_base', '_candidate'), validate='one_to_one')
    expected = len(joined)
    keep = np.isfinite(joined[[column+'_base', column+'_candidate',
                              'actual_advance_base', 'actual_advance_candidate']]).all(axis=1)
    joined = joined[keep].copy()
    joined['delta'] = ((joined[column+'_candidate']-joined.actual_advance_candidate).abs()
                       -(joined[column+'_base']-joined.actual_advance_base).abs())
    clusters = joined.groupby('quarter').delta.agg(['sum', 'count'])
    result = {'n_expected': expected, 'n_paired': len(joined), 'quarters': len(clusters),
              'draws': draws, 'seed': seed, 'mae_change_candidate_minus_baseline': None,
              'descriptive_90pct_interval': None,
              'limitation': 'Descriptive quarter clusters; no adjustment for selection, cross-quarter dependence, or revised inputs.'}
    if clusters.empty:
        return result
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(clusters), size=(draws, len(clusters)))
    changes = clusters['sum'].to_numpy()[index].sum(axis=1)/clusters['count'].to_numpy()[index].sum(axis=1)
    result.update(mae_change_candidate_minus_baseline=float(joined.delta.mean()),
                  descriptive_90pct_interval=np.quantile(changes, [.05, .95]).tolist())
    return result


def _numeric_leaves(value, prefix=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _numeric_leaves(child, f'{prefix}.{key}' if prefix else str(key))
    elif isinstance(value, (int, float)) and np.isfinite(value):
        yield prefix, float(value)


def hf_diagnostics(frame: pd.DataFrame) -> dict:
    """Preserve raw diagnostic field names, including caps and per-feature values."""
    result = {}
    for column in frame:
        if not column.startswith('hf_'):
            continue
        values = {}
        malformed = 0
        for value in frame[column].dropna():
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except (ValueError, TypeError):
                    malformed += 1
                    continue
            for key, number in _numeric_leaves(value):
                values.setdefault(key or column, []).append(number)
        result[column] = {'malformed_rows': malformed, 'fields': {}}
        for key, numbers in values.items():
            vector = np.asarray(numbers)
            result[column]['fields'][key] = {'n': len(vector), 'mean': float(vector.mean()),
                'mean_absolute': float(np.abs(vector).mean()), 'min': float(vector.min()),
                'max': float(vector.max()), 'nonzero_fraction': float((vector != 0).mean())}
    return result


def load_frames(folder: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for name in NAMES:
        frame = pd.read_csv(folder/f'{name}.csv', parse_dates=['ref_date'])
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError(f'{name}: missing or duplicate forecast grid keys')
        if 'days_to_release' not in frame or frame.days_to_release.isna().any():
            raise ValueError(f'{name}: missing release horizon')
        frames[name] = frame.sort_values(KEYS).reset_index(drop=True)
    baseline = frames['baseline']
    for name, frame in frames.items():
        if not frame[KEYS].equals(baseline[KEYS]):
            raise ValueError(f'{name}: forecast grid differs from baseline')
        for field in ('days_to_release', 'actual_advance'):
            if not np.allclose(frame[field], baseline[field], equal_nan=True):
                raise ValueError(f'{name}: {field} differs from baseline')
    return frames


def run(folder: Path, draws: int = 5000) -> dict:
    if draws < 1:
        raise ValueError('draws must be positive')
    frames = load_frames(folder)
    input_n = len(frames['baseline'])
    frames = {name: frame[frame.days_to_release > 0].copy() for name, frame in frames.items()}
    baseline_sets = sample_frames(frames['baseline'])
    summary = {'data_policy': 'Revised inputs with approximate publication lags; advance GDP outcomes. Not release-vintage or prospective validation.',
               'baseline_policy': 'Item-5 selected component specification with existing HF adjustment',
               'input_grid_dates': input_n, 'common_pre_release_dates': len(frames['baseline']),
               'release_day_or_later_excluded': input_n-len(frames['baseline']),
               'experiments': {}, 'paired_quarter_bootstrap': {},
               'sha256': {name: hashlib.sha256((folder/f'{name}.csv').read_bytes()).hexdigest() for name in NAMES}}
    for name, frame in frames.items():
        summary['experiments'][name] = {}
        summary['paired_quarter_bootstrap'][name] = {}
        for sample, part in sample_frames(frame).items():
            stats = score(part)
            last = part.sort_values('ref_date').groupby('quarter').tail(1)
            stats['last_per_quarter'] = score(last)
            stats['horizons'] = {}
            for label, mask in [('1-7d', part.days_to_release.between(1, 7)),
                                ('8-21d', part.days_to_release.between(8, 21)),
                                ('22-45d', part.days_to_release.between(22, 45)),
                                ('46+d', part.days_to_release >= 46)]:
                stats['horizons'][label] = score(part[mask])
            stats['hf_diagnostics'] = hf_diagnostics(part)
            summary['experiments'][name][sample] = stats
            if name != 'baseline':
                summary['paired_quarter_bootstrap'][name][sample] = {
                    label: paired_bootstrap(baseline_sets[sample], part, column, draws)
                    for label, column in [('headline', 'nowcast'), ('bridge', 'bridge')]}
    (folder/'experiment_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=BACKTEST_DIR/'gdp_hf')
    parser.add_argument('--bootstrap-draws', type=int, default=5000)
    args = parser.parse_args()
    report = run(args.folder, args.bootstrap_draws)
    print(json.dumps({name: {sample: stats['headline'] for sample, stats in samples.items()}
                      for name, samples in report['experiments'].items()}, indent=2))
