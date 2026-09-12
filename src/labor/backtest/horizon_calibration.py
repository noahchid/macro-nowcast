"""Research-only release-causal empirical uncertainty scorecards.

One residual per economic target period enters each pool. No production error
store or signal is modified. Quantiles and probabilities use only outcomes
released strictly before the forecast date, with a minimum unique-period count.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labor.data.fred_fetcher import _load_config
from shared.paths import BACKTEST_DIR


def interval_score(actual, lower, upper, level):
    alpha = 1-level
    return upper-lower + 2/alpha*max(lower-actual, 0) + 2/alpha*max(actual-upper, 0)


def _event(values, direction, threshold):
    if direction == 'gt':
        return np.asarray(values) > threshold
    if direction == 'lt':
        return np.asarray(values) < threshold
    raise ValueError('Threshold direction must be gt or lt')


def _prepare(panel):
    frame = panel.copy()
    for col in ('target_period', 'forecast_date', 'release_date'):
        frame[col] = pd.to_datetime(frame[col])
    if frame[['target', 'target_period', 'forecast_date', 'release_date']].isna().any().any():
        raise ValueError('Missing target/forecast/release dates')
    if frame.duplicated(['target', 'target_period', 'forecast_date']).any():
        raise ValueError('Duplicate forecast target/date')
    calculated = (frame.release_date-frame.forecast_date).dt.total_seconds()/86400
    if not np.allclose(pd.to_numeric(frame.days_to_release, errors='coerce'), calculated, equal_nan=False):
        raise ValueError('days_to_release does not match release_date minus forecast_date')
    for _, group in frame.groupby(['target','target_period']):
        if group.release_date.nunique() != 1 or group.actual_first.nunique(dropna=False) != 1:
            raise ValueError('Inconsistent first-release date or actual across forecast rows')
    if 'horizon' not in frame:
        frame['horizon'] = frame.days_to_release.astype(str)
    return frame


def select_history(panel, target, period, cutoff, method, horizon, window,
                   pooled_policy='last_target_month'):
    known = panel[(panel.target == target) & (panel.release_date < cutoff) &
                  (panel.forecast_date < panel.release_date) & (panel.target_period < period)].copy()
    if method == 'exact_horizon':
        known = known[known.horizon == horizon]
    elif method == 'pooled':
        if pooled_policy == 'last_target_month':
            known = known[known.forecast_date.dt.to_period('M') == known.target_period.dt.to_period('M')]
        elif pooled_policy != 'last_pre_release':
            raise ValueError('Unknown pooled policy')
    # Pick one expected receipt per target before checking missingness; never
    # use convenient earlier residuals to silently repair a missing final pair.
    known = known.sort_values('forecast_date').groupby('target_period').tail(1)
    known = known[np.isfinite(known[['forecast', 'actual_first']]).all(axis=1)]
    known = known.sort_values(['release_date', 'target_period'])
    return known.tail(window) if window is not None else known


def evaluate_panel(panel, thresholds, outcomes=None, windows=(None, 12, 24, 36),
                   min_history=12, score_start='2023-01-01', pooled_policy='last_target_month'):
    """Return interval rows, probability rows, summary for a dated forecast panel.

    ``thresholds`` maps target to lists of {key,direction,value}. ``outcomes``
    optionally supplies a longer first-release outcome history for the prior
    outcome baseline; it must contain target,target_period,release_date,actual_first.
    ``horizon`` may supply caller-defined buckets; latest date wins per period.
    """
    if min_history < 1 or any(w is not None and w < 1 for w in windows):
        raise ValueError('History limits must be positive')
    frame = _prepare(panel)
    actuals = (frame[['target', 'target_period', 'release_date', 'actual_first']]
               .drop_duplicates() if outcomes is None else outcomes.copy())
    actuals['target_period'] = pd.to_datetime(actuals.target_period)
    actuals['release_date'] = pd.to_datetime(actuals.release_date)
    if actuals.duplicated(['target', 'target_period']).any():
        raise ValueError('Outcomes must have one first release per target period')
    check = frame[['target','target_period','release_date','actual_first']].drop_duplicates().merge(
        actuals[['target','target_period','release_date','actual_first']],
        on=['target','target_period'], suffixes=('_frame','_outcome'), validate='one_to_one')
    if not check.release_date_frame.equals(check.release_date_outcome) or not np.allclose(
            check.actual_first_frame, check.actual_first_outcome, equal_nan=True):
        raise ValueError('Explicit outcomes disagree with forecast-panel first releases')
    intervals, probabilities = [], []
    for row in frame[frame.forecast_date < frame.release_date].itertuples():
        for method in ('pooled', 'exact_horizon', 'prior_outcomes'):
            for window in windows:
                if method == 'prior_outcomes':
                    known = actuals[(actuals.target == row.target) & (actuals.release_date < row.forecast_date) &
                                    (actuals.target_period < row.target_period)].sort_values(['release_date', 'target_period'])
                    known = known[np.isfinite(known.actual_first)]
                    if window is not None:
                        known = known.tail(window)
                    values = known.actual_first.to_numpy()
                else:
                    known = select_history(frame, row.target, row.target_period, row.forecast_date,
                                           method, row.horizon, window, pooled_policy)
                    values = row.forecast + (known.actual_first-known.forecast).to_numpy()
                status = ('insufficient_history' if len(known) < min_history else
                          ('forecast_missing' if not np.isfinite(row.forecast) and method != 'prior_outcomes' else 'ok'))
                base = dict(target=row.target, target_period=str(row.target_period.date()),
                    forecast_date=str(row.forecast_date.date()), release_date=str(row.release_date.date()),
                    horizon=str(row.horizon), days_to_release=row.days_to_release,
                    method=method, window='expanding' if window is None else str(window),
                    n_history=len(known), history_last_release=str(known.release_date.max().date()) if len(known) else None,
                    actual_first=row.actual_first, forecast=row.forecast, status=status)
                for level in (.8, .9):
                    lower, upper = (np.quantile(values, [(1-level)/2, 1-(1-level)/2]) if status == 'ok'
                                    else (np.nan, np.nan))
                    intervals.append(dict(base, level=level, lower=lower, upper=upper,
                        covered=float(lower <= row.actual_first <= upper) if status == 'ok' and np.isfinite(row.actual_first) else np.nan,
                        width=upper-lower,
                        interval_score=interval_score(row.actual_first, lower, upper, level) if status == 'ok' and np.isfinite(row.actual_first) else np.nan))
                for threshold in thresholds.get(row.target, []):
                    probability = float(_event(values, threshold['direction'], threshold['value']).mean()) if status == 'ok' else np.nan
                    outcome = float(_event(row.actual_first, threshold['direction'], threshold['value'])) if np.isfinite(row.actual_first) else np.nan
                    probabilities.append(dict(base, threshold=threshold['key'], probability=probability,
                        outcome=outcome, brier=(probability-outcome)**2))
    interval_frame = pd.DataFrame(intervals)
    probability_frame = pd.DataFrame(probabilities)
    summary = summarize(interval_frame, probability_frame, score_start)
    summary['policy'] = {'min_unique_periods': min_history, 'windows': list(windows),
        'pooled_policy': pooled_policy, 'quantiles': 'Empirical linear quantiles; no parametric distribution or finite-sample coverage guarantee.',
        'release_cutoff': 'release_date strictly before forecast_date; same-day and own-target outcomes excluded',
        'score_start': score_start, 'limitations': ['Expanding history is not minimum-width model selection.',
        'Intervals and event probabilities share one empirical prior residual/outcome distribution.',
        'Research scores do not establish production calibration; correlated target dates are not independent trials.']}
    return interval_frame, probability_frame, summary


def summarize(intervals, probabilities, score_start='2023-01-01'):
    result = {'samples': {}}
    covid_start, covid_end = '2020-03-01', '2020-06-30'
    for name, start, end, ex_covid in [('stress_all', '1900-01-01', None, False),
        ('development_ex_covid_before_2023', '1900-01-01', '2023-01-01', True),
        ('since_2023', score_start, None, False), ('since_2025', '2025-01-01', None, False)]:
        result['samples'][name] = {}
        for kind, frame, groups, measures in [('intervals', intervals, ['target','method','window','horizon','level'], ['covered','width','interval_score']),
                                              ('probabilities', probabilities, ['target','method','window','horizon','threshold'], ['brier'])]:
            if frame.empty:
                result['samples'][name][kind] = []
                continue
            part = frame[frame.target_period >= start]
            if end is not None:
                part = part[part.target_period < end]
            if ex_covid:
                covid = ((part.target.ne('gdp') & part.target_period.between(covid_start, covid_end)) |
                         (part.target.eq('gdp') & part.target_period.isin(['2020-01-01','2020-04-01','2020-07-01'])))
                part = part[~covid]
            part = part.copy()
            common_keys = ['target','horizon', 'level' if kind == 'intervals' else 'threshold',
                           'target_period','forecast_date']
            valid_flags = np.isfinite(part[measures]).all(axis=1)
            part['_common'] = valid_flags.groupby([part[column] for column in common_keys], dropna=False).transform('all')
            rows = []
            for key, data in part.groupby(groups, dropna=False):
                valid = data[np.isfinite(data[measures]).all(axis=1)]
                item = dict(zip(groups, key))
                item.update(n_expected=len(data), n_scored=len(valid), unique_periods=valid.target_period.nunique(),
                            insufficient_history=int((data.status == 'insufficient_history').sum()),
                            forecast_missing=int((data.status == 'forecast_missing').sum()))
                item.update({measure: float(valid[measure].mean()) if len(valid) else None for measure in measures})
                common = data[data['_common']]
                item['common'] = {'n_scored': len(common), 'unique_periods': common.target_period.nunique(),
                    **{measure: float(common[measure].mean()) if len(common) else None for measure in measures}}
                if kind == 'probabilities':
                    item['events'] = int(valid.outcome.sum()) if len(valid) else 0
                    item['event_rate'] = float(valid.outcome.mean()) if len(valid) else None
                    item['common']['events'] = int(common.outcome.sum()) if len(common) else 0
                    item['common']['event_rate'] = float(common.outcome.mean()) if len(common) else None
                rows.append(item)
            result['samples'][name][kind] = rows
    return result


def run(output, score_start='2023-01-01'):
    paths = [BACKTEST_DIR/'labor_ensemble_learning/predictions.csv',
             BACKTEST_DIR/'labor_release_vintages/model_forecasts.csv',
             BACKTEST_DIR/'labor_release_vintages/outcomes.csv']
    payroll = pd.read_csv(paths[0]);payroll = payroll[payroll.model == 'equal']
    unemployment = pd.read_csv(paths[1]);unemployment = unemployment[unemployment.target == 'unemployment']
    outcomes = pd.read_csv(paths[2])
    unemployment = unemployment.merge(outcomes, on=['target','target_period'], validate='many_to_one')
    unemployment['days_to_release'] = (pd.to_datetime(unemployment.release_date)-pd.to_datetime(unemployment.forecast_date)).dt.days
    columns = ['target','target_period','forecast_date','release_date','days_to_release','forecast','actual_first']
    panel = pd.concat([payroll[columns], unemployment[columns]], ignore_index=True)
    thresholds = {target: config['thresholds'] for target, config in _load_config()['targets'].items()}
    interval_rows, probability_rows, summary = evaluate_panel(panel, thresholds, outcomes=outcomes, score_start=score_start)
    output.mkdir(parents=True, exist_ok=True)
    interval_rows.to_csv(output/'intervals.csv', index=False)
    probability_rows.to_csv(output/'probabilities.csv', index=False)
    summary['input_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    summary['limitations'] = ['NFP equal-model error history starts2019; unemployment model error history starts2023.',
        'Prior-outcome baseline reuses longer outcome histories beginning2019; differing scored coverage is reported explicitly.',
        'No external pulls, runtime state edits, or calibrated production claim.']
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f'Saved {len(interval_rows)} interval and {len(probability_rows)} probability rows to {output}')
    return interval_rows, probability_rows, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BACKTEST_DIR/'labor_horizon_calibration')
    parser.add_argument('--score-start', default='2023-01-01')
    args = parser.parse_args()
    run(args.output, args.score_start)
