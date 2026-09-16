"""Legacy revised-data probability screen; target-clock proxy, not release causal."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from shared.calibration import validate_calibration, expanding_raw_probs
from shared.paths import ROOT
from shared.signal import _json_safe
from inflation.nowcast.calibration_store import COVID_EXCLUDE, PROB_THRESHOLDS, WALKFORWARD_CSV

POLICIES = ['legacy', 'current_isotonic', 'raw_t_blend', 'empirical_residual', 'prior_frequency', 'blend50']


def evaluate(wf, eval_start=None):
    wf = wf.copy()
    for col in ['train_end', 'forecast_date']:
        wf[col] = pd.to_datetime(wf[col])
        if wf[col].isna().any(): raise ValueError('Missing target-clock dates')
    if (wf.train_end >= wf.forecast_date).any(): raise ValueError('Training clock must precede target')
    if wf.duplicated(['forecast_date', 'horizon']).any(): raise ValueError('Duplicate target/horizon')
    eval_start = pd.Timestamp(eval_start) if eval_start is not None else wf.forecast_date.max()-pd.DateOffset(months=23)
    records = []
    for horizon, group in wf.groupby('horizon'):
        frame = group.rename(columns={'train_end':'known_time', 'forecast_date':'date',
                                      'predicted_headline':'forecast', 'actual_headline':'actual'})
        frame = frame.sort_values('date').reset_index(drop=True)
        # Separate calls prohibit repeated target labels across horizon training.
        raw = expanding_raw_probs(frame, PROB_THRESHOLDS, exclude_windows=COVID_EXCLUDE)
        current = validate_calibration(frame, PROB_THRESHOLDS, eval_start=eval_start,
                                       exclude_windows=COVID_EXCLUDE)
        if current.empty: continue
        current = current.set_index('date')
        for row in raw[raw.date >= eval_start].itertuples():
            if row.date not in current.index: continue
            history = frame[(frame.date <= row.known_time) & (frame.date < row.date)].copy()
            for start, end in COVID_EXCLUDE:
                history = history[~history.date.between(start, end)]
            history = history[np.isfinite(history[['forecast','actual']]).all(axis=1)]
            errors = history.actual-history.forecast
            original = group[group.forecast_date == row.date].iloc[0]
            for threshold in PROB_THRESHOLDS:
                legacy = original[f'prob_gt_{threshold:.2f}']
                iso = current.loc[row.date, f'cal_prob_{threshold}']
                raw_prob = raw.loc[raw.date == row.date, f'prob_{threshold}'].iloc[0]
                values = dict(legacy=legacy, current_isotonic=iso, raw_t_blend=raw_prob,
                              empirical_residual=float((row.forecast+errors > threshold).mean()) if len(errors) else np.nan,
                              prior_frequency=float((history.actual > threshold).mean()) if len(history) else np.nan,
                              blend50=.5*legacy+.5*iso)
                records.append(dict(date=row.date, known_time=row.known_time, horizon=int(horizon),
                                    threshold=threshold, actual=row.actual,
                                    outcome=float(row.actual > threshold) if np.isfinite(row.actual) else np.nan,
                                    n_training_targets=len(history), **values))
    return pd.DataFrame(records)


def summarize(predictions):
    rows=[]
    for horizon in ['all', *sorted(predictions.horizon.unique())]:
        selected=predictions if horizon=='all' else predictions[predictions.horizon==horizon]
        for threshold, group in selected.groupby('threshold'):
            common=group[np.isfinite(group[POLICIES+['outcome']]).all(axis=1)
                         & group[POLICIES].ge(0).all(axis=1) & group[POLICIES].le(1).all(axis=1)]
            base=((common.legacy-common.outcome)**2).mean()
            for policy in POLICIES:
                brier=((common[policy]-common.outcome)**2).mean()
                unique=common.drop_duplicates('date')
                rows.append(dict(horizon=horizon,threshold=threshold,policy=policy,attempted=len(group),
                                 n=len(common),targets=common.date.nunique(),events=int(common.outcome.sum()),
                                 unique_target_events=int(unique.outcome.sum()),brier=brier,baseline_brier=base,
                                 mean_probability=common[policy].mean(),
                                 passes_brier_requirement=bool(len(common) and brier<=base+1e-12)))
    return pd.DataFrame(rows)


def run(output=ROOT/'results/backtest/probability_validation/inflation'):
    output=Path(output)
    paths=[WALKFORWARD_CSV,Path(__file__),ROOT/'src/shared/calibration.py',ROOT/'src/inflation/nowcast/calibration_store.py']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    wf=pd.read_csv(WALKFORWARD_CSV)
    predictions=evaluate(wf);summary=summarize(predictions)
    assert hashes=={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output.mkdir(parents=True,exist_ok=True)
    predictions.to_csv(output/'predictions.csv',index=False);summary.to_csv(output/'summary.csv',index=False)
    report={'policy':'legacy_revised_target_clock_same_horizon_unique_targets', 'input_sha256':hashes,
            'evaluation_start':str(predictions.date.min().date()),'evaluation_end':str(predictions.date.max().date()),
            'rows':len(predictions),'summary':summary.to_dict('records'),
            'limitations':['Legacy revised inputs and targets; train_end is only a target-clock availability proxy, not release-causal evidence.',
                           'Current isotonic algorithm evaluated separately per horizon; production validator may pool isotonic pairs across horizons.',
                           'All six policies share finite probability/outcome rows at each threshold. Zero-event thresholds retained.',
                           'Empirical residual and prior frequency are unfloored diagnostic baselines; existing t-blend/isotonic floors unchanged.',
                           'Current learned probabilities and fixed blend not promoted. Existing coverage and per-threshold Brier gate unchanged.',
                           'Reused development data; no independently held-out or prospective validation.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    print(summary[(summary.horizon=='all') & (summary.policy=='current_isotonic')].to_string(index=False))
    return report


if __name__=='__main__': run()
