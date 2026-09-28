"""Item 32: stable claims candidates on the frozen causal release grid (research only).

Candidates and the promotion gate are pre-registered in docs/CLAIMS_STABILITY.md.
Nothing here writes production state or changes ClaimsModel.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from shared.paths import ROOT
from shared.signal import _json_safe
from shared.vintage import read_cache
from labor.backtest.claims_causal import weekly_snapshot
from labor.backtest.claims_selection import bands
from labor.models.claims_model import ClaimsModel
from labor.models.model_registry import build_target_configs

POLICIES = ['corrected_core', 'last_known', 'last_four_week_mean', 'guarded_core',
            'stable_core', 'log_core', 'log_huber', 'log_direct']
BASELINES = ['last_known', 'last_four_week_mean']
GUARD = (0.5, 2.0)
MAX_MULTIPLE = 2.0
BASELINE_TOLERANCE = 1.05
HORIZONS = (28, 14, 7, 1)
DEV_WINDOWS = ('dev_all', 'dev_ex2020', 'stress2020')


def preregistration_sha256():
    """Hash the pre-registered gate only; results are appended below it later."""
    text = (ROOT / 'docs/CLAIMS_STABILITY.md').read_text()
    return hashlib.sha256(text.split('\n## Results', 1)[0].encode()).hexdigest()


def core_config():
    config = copy.deepcopy(build_target_configs()['icsa'])
    config.predictors = [p for p in config.predictors if p.get('source') != 'daily']
    # The screen's candidates are defined relative to the legacy level/OLS core.
    config.model_scale, config.estimator = 'level', 'ols'
    return config


def admissible(forecast, known_max):
    return bool(np.isfinite(forecast) and 0 < forecast <= MAX_MULTIPLE * known_max)


def guarded(forecast, last_known):
    lo, hi = GUARD
    if np.isfinite(forecast) and lo <= forecast / last_known <= hi:
        return float(forecast)
    return float(last_known)


def max_root(params, key='icsa'):
    """Largest companion-root modulus of the effective AR(4) in the target.

    The prior 4-week mean spreads its coefficient equally over lags 1-4.
    Exogenous inputs are held during recursion and do not affect stability.
    """
    params = dict(params)
    lags = np.zeros(4)
    found = False
    for lag in (1, 2, 3, 4):
        name = f'{key}_ar{lag}'
        if name in params:
            lags[lag - 1] += params[name]
            found = True
    if f'{key}_4wma' in params:
        lags += params[f'{key}_4wma'] / 4
        found = True
    if not found:
        return np.nan
    companion = np.zeros((4, 4))
    companion[0] = lags
    companion[1:, :3] = np.eye(3)
    return float(np.abs(np.linalg.eigvals(companion)).max())


def log_panel(panel):
    frame = panel.copy()
    for column in ('icsa', 'ccsa'):
        if column in frame:
            frame[column] = np.log(frame[column].where(frame[column] > 0))
    return frame


def fit_candidate(training, last, config, policy):
    """Fit a recursive candidate on the as-of snapshot; None when the fit fails."""
    frame = log_panel(training) if policy in ('log_core', 'log_huber') else training
    model = ClaimsModel(config)
    if not model.fit(frame, str(pd.Timestamp(last).date())):
        return None
    if policy == 'log_huber' and not model._using_fallback:
        features = model.prepare_features(frame)
        sample = features.loc[pd.Timestamp(config.train_start):pd.Timestamp(last)]
        model.model = sm.RLM(sample[model.target_col], sm.add_constant(sample[model.feature_cols]),
                             M=sm.robust.norms.HuberT()).fit()
    return model


def forecast_candidate(model, panel, target, policy):
    if model is None:
        return np.nan
    if policy in ('log_core', 'log_huber'):
        value = model.forecast_one(log_panel(panel), target)
        return float(np.exp(value)) if np.isfinite(value) else np.nan
    return model.forecast_one(panel, target)


def direct_forecast(panel, target, train_start, minimum=52):
    """Log OLS of y[t+s] on information at t, for the step count s to target."""
    frame = log_panel(ClaimsModel.calendar_panel(panel))
    known = frame.icsa.dropna()
    if known.empty:
        return np.nan
    last = known.index.max()
    steps = (pd.Timestamp(target) - last).days // 7
    if not 1 <= steps <= 6:
        return np.nan
    y = frame.icsa
    # CCSA for week t-1 is released with ICSA for week t; hold it at most six weeks.
    ccsa = frame.ccsa.shift(1)
    features = pd.DataFrame({'l0': y, 'l1': y.shift(1), 'l3': y.shift(3),
                             'm4': y.rolling(4, min_periods=4).mean(), 'c1': ccsa})
    origin = features.loc[last].copy()
    if not np.isfinite(origin.c1):
        carried = ccsa.loc[:last].dropna()
        if len(carried) and (last - carried.index[-1]).days <= 42:
            origin['c1'] = carried.iloc[-1]
    if not np.isfinite(origin.values).all():
        return np.nan
    pairs = features.assign(y=y.shift(-steps))
    pairs = pairs.loc[pd.Timestamp(train_start):last - pd.Timedelta(weeks=steps)].dropna()
    if len(pairs) < minimum:
        return np.nan
    columns = list(features.columns)
    fit = sm.OLS(pairs.y, sm.add_constant(pairs[columns], has_constant='add'))
    fit = fit.fit()
    row = np.concatenate([[1.0], origin[columns].to_numpy(dtype=float)])
    return float(np.exp(row @ fit.params.to_numpy()))


def candidates(panel, target, config):
    """All fitted candidates for one cutoff snapshot."""
    known = panel.icsa.dropna()
    last = known.index.max()
    training = panel.loc[pd.Timestamp(config.train_start):last]
    result = {}
    core = fit_candidate(training, last, config, 'core')
    result['refit_core'] = forecast_candidate(core, panel, target, 'core')
    result['core_root'] = max_root(core.model.params) if core is not None else np.nan
    for policy in ('log_core', 'log_huber'):
        model = fit_candidate(training, last, config, policy)
        result[policy] = forecast_candidate(model, panel, target, policy)
        result[f'{policy}_root'] = max_root(model.model.params) if model is not None else np.nan
    result['log_direct'] = direct_forecast(panel.loc[:last], target, config.train_start)
    result['known_max'] = float(known.max())
    return result


WINDOWS = {
    'dev_all': lambda t: (t.dt.year >= 2015) & (t.dt.year <= 2022),
    'dev_ex2020': lambda t: (t.dt.year >= 2015) & (t.dt.year <= 2022) & (t.dt.year != 2020),
    'stress2020': lambda t: t.dt.year == 2020,
    'holdout': lambda t: t.dt.year >= 2023,
    'since2025': lambda t: t.dt.year >= 2025,
}


def score(panel, policies=POLICIES):
    rows = []
    target = pd.to_datetime(panel.target_period)
    for window, rule in WINDOWS.items():
        for horizon in HORIZONS:
            attempted = panel[rule(target) & (panel.horizon_days == horizon)]
            sample = attempted[np.isfinite(attempted[policies + ['actual_first']]).all(axis=1)]
            for policy in policies:
                error = sample[policy] - sample.actual_first
                bad = sum(not admissible(f, m) for f, m in zip(sample[policy], sample.known_max))
                rows.append(dict(window=window, horizon=horizon, policy=policy, attempted=len(attempted),
                                 n=len(sample), mae=abs(error).mean(), rmse=np.sqrt((error ** 2).mean()),
                                 bias=error.mean(), max_forecast=sample[policy].max(), inadmissible=bad))
    return pd.DataFrame(rows)


def gate(summary, policies):
    """Apply the pre-registered two-stage gate to a score() table."""
    table = summary.set_index(['window', 'horizon', 'policy'])
    out = {}
    for policy in policies:
        stage1 = all(table.loc[(w, h, policy), 'inadmissible'] == 0 and
                     table.loc[(w, h, policy), 'mae'] < table.loc[(w, h, 'corrected_core'), 'mae']
                     for w in DEV_WINDOWS for h in HORIZONS)
        stage2 = stage1 and all(
            table.loc[('holdout', h, policy), 'inadmissible'] == 0 and
            table.loc[('holdout', h, policy), 'mae'] < table.loc[('holdout', h, 'corrected_core'), 'mae'] and
            table.loc[('holdout', h, policy), 'mae'] <=
            BASELINE_TOLERANCE * min(table.loc[('holdout', h, b), 'mae'] for b in BASELINES)
            for h in HORIZONS)
        out[policy] = {'stage1': bool(stage1), 'stage2': bool(stage2)}
    return out


def log_bands(panel, policies):
    """Matching released-error bands on the log scale (positive by construction)."""
    logged = panel.copy()
    for column in policies + ['actual_first']:
        logged[column] = np.log(logged[column].where(logged[column] > 0))
    result = bands(logged, policies)
    for column in ('forecast', 'actual_first', 'lower', 'upper'):
        result[column] = np.exp(result[column])
    return result


def threshold_probabilities(panel, policies, thresholds, window=52, minimum=26):
    """Exceedance probabilities from prior released same-horizon log errors.

    Climatology is the exceedance rate of the same prior released outcomes.
    """
    records = []
    for row in panel.itertuples():
        hist = panel[(panel.target_period < row.target_period) & (panel.release_date < row.forecast_date)
                     & (panel.forecast_date < row.forecast_date) & (panel.horizon_days == row.horizon_days)]
        for policy in policies:
            history = hist[np.isfinite(hist[[policy, 'actual_first']]).all(axis=1) & (hist[policy] > 0)]
            history = history.sort_values('release_date').tail(window)
            ratio = history.actual_first / history[policy]
            point = getattr(row, policy)
            for threshold in thresholds:
                enough = len(history) >= minimum and np.isfinite(point) and point > 0
                records.append(dict(target_period=row.target_period, horizon_days=row.horizon_days,
                                    policy=policy, threshold=threshold, event=bool(row.actual_first > threshold),
                                    probability=float((point * ratio > threshold).mean()) if enough else np.nan,
                                    climatology=float((history.actual_first > threshold).mean()) if enough else np.nan))
    return pd.DataFrame(records)


def probability_scores(probabilities):
    rows = []
    target = pd.to_datetime(probabilities.target_period)
    for window, rule in WINDOWS.items():
        part = probabilities[rule(target)].copy()
        part['finite'] = np.isfinite(part.probability)
        common = part[part.groupby(['target_period', 'horizon_days', 'threshold']).finite.transform('all')]
        for (horizon, threshold, policy), group in common.groupby(['horizon_days', 'threshold', 'policy']):
            brier = ((group.probability - group.event) ** 2).mean()
            climate = ((group.climatology - group.event) ** 2).mean()
            rows.append(dict(window=window, horizon=horizon, threshold=threshold, policy=policy, n=len(group),
                             events=int(group.event.sum()), brier=brier, climatology_brier=climate))
    return pd.DataFrame(rows)


def interval_scores(intervals):
    rows = []
    target = pd.to_datetime(intervals.target_period)
    for window, rule in WINDOWS.items():
        for horizon in HORIZONS:
            part = intervals[rule(target) & (intervals.horizon_days == horizon)].copy()
            part['finite'] = np.isfinite(part[['lower', 'upper', 'actual_first']]).all(axis=1) & \
                (part.lower <= part.upper)
            # Common cohort per method: targets where every policy has a finite band.
            common = part[part.groupby(['method', 'target_period']).finite.transform('all')]
            for (method, policy), group in common.groupby(['method', 'policy']):
                width = group.upper - group.lower
                penalty = 20 * (group.lower - group.actual_first).clip(lower=0) + \
                    20 * (group.actual_first - group.upper).clip(lower=0)
                rows.append(dict(window=window, horizon=horizon, method=method, policy=policy, n=len(group),
                                 coverage=group.actual_first.between(group.lower, group.upper).mean(),
                                 width=width.mean(), interval_score=(width + penalty).mean(),
                                 negative_lower=int((group.lower < 0).sum())))
    return pd.DataFrame(rows)


def run(output=ROOT / 'results/backtest/claims_stability'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'results/backtest/claims_causal'
    manifest = json.loads((source / 'report.json').read_text())
    paths = {sid: Path(p) for sid, p in manifest['input_files'].items()}
    for sid, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['input_sha256'][sid]:
            raise ValueError('Original claims vintage input changed: ' + sid)
    sources = [source / 'report.json', source / 'predictions.csv', ROOT / 'src/labor/models/claims_model.py',
               Path(__file__), ROOT / 'src/labor/config/targets.yaml', *paths.values()]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    hashes['preregistration'] = preregistration_sha256()
    original = pd.read_csv(source / 'predictions.csv')
    keys = ['target_period', 'forecast_date', 'release_date', 'horizon_days', 'actual_first']
    grid = original[original.model == 'corrected_core'][keys + ['forecast', 'steps']].rename(
        columns={'forecast': 'corrected_core'})
    for name in BASELINES:
        grid = grid.merge(original[original.model == name][keys + ['forecast']].rename(columns={'forecast': name}),
                          on=keys, validate='one_to_one')
    for column in ('target_period', 'forecast_date', 'release_date'):
        grid[column] = pd.to_datetime(grid[column])
    frames = {sid: read_cache(path, sid) for sid, path in paths.items()}
    config = core_config()
    rows, snapshots = [], {}
    for i, row in enumerate(grid.sort_values('forecast_date').itertuples(index=False)):
        if row.forecast_date not in snapshots:
            snapshots = {row.forecast_date: weekly_snapshot(frames, row.forecast_date)}
        panel = snapshots[row.forecast_date][['icsa', 'ccsa']]
        result = row._asdict()
        result.update(candidates(panel, row.target_period, config))
        result['guarded_core'] = guarded(row.corrected_core, row.last_known)
        stable = np.isfinite(result['core_root']) and result['core_root'] < 1
        result['stable_core'] = row.corrected_core if stable and np.isfinite(row.corrected_core) else row.last_known
        rows.append(result)
        if i % 200 == 0:
            print(f'Claims stability {i}/{len(grid)}', flush=True)
    panel = pd.DataFrame(rows)
    both = np.isfinite(panel[['corrected_core', 'refit_core']]).all(axis=1)
    reproduction = float((panel.corrected_core - panel.refit_core)[both].abs().max())
    summary = score(panel)
    verdict = gate(summary, [p for p in POLICIES if p != 'corrected_core'])
    level = bands(panel, POLICIES).assign(method='level')
    logged = log_bands(panel, POLICIES).assign(method='log')
    intervals = pd.concat([level, logged], ignore_index=True)
    interval_summary = interval_scores(intervals)
    thresholds = [t['value'] for t in config.thresholds]
    probabilities = threshold_probabilities(panel, POLICIES, thresholds)
    probability_summary = probability_scores(probabilities)
    probability_summary.to_csv(output / 'probability_summary.csv', index=False)
    panel.to_csv(output / 'predictions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    intervals.to_csv(output / 'intervals.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    summary.to_csv(output / 'summary.csv', index=False)
    interval_summary.to_csv(output / 'interval_summary.csv', index=False)
    after = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    after['preregistration'] = preregistration_sha256()
    if hashes != after:
        raise ValueError('Claims stability inputs changed during the run')
    report = {'hashes': hashes, 'rows': len(panel), 'targets': int(panel.target_period.nunique()),
              'refit_core_max_abs_difference': reproduction,
              'availability': {p: int(np.isfinite(panel[p]).sum()) for p in POLICIES},
              'explosive_core_fits': int((panel.core_root >= 1).sum()),
              'gate': verdict, 'metrics': summary.to_dict('records'),
              'interval_metrics': interval_summary.to_dict('records'),
              'probability_metrics': probability_summary.to_dict('records'),
              'limitations': [
                  'Research only; production ClaimsModel, calibration and signals unchanged.',
                  'Refit at every cutoff rather than the Thursday production refit cadence.',
                  'Holdout 2023+ is untouched for new candidates only; item 22 already reported baselines there.',
                  'Several candidates are compared on the same data; a pass is development evidence.',
                  'Horizons of one target are dependent; empirical bands carry no coverage guarantee.']}
    (output / 'report.json').write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    report = run()
    print(json.dumps(report['gate'], indent=2))
