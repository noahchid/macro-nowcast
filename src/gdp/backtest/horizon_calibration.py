"""GDP horizon uncertainty experiments on fixed point forecasts, never live state."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT, BACKTEST_DIR
from gdp.nowcast.calibration import conditional_interval


def panel_from_trajectory(trajectory):
    panel = pd.DataFrame({
        'target': 'gdp', 'target_period': pd.PeriodIndex(trajectory.quarter.str.replace('-Q','Q'), freq='Q').start_time.strftime('%Y-%m-%d'),
        'forecast_date': trajectory.ref_date,
        'release_date': (pd.to_datetime(trajectory.ref_date) + pd.to_timedelta(trajectory.days_to_release, unit='D')).dt.strftime('%Y-%m-%d'),
        'days_to_release': trajectory.days_to_release,
        'forecast': trajectory.nowcast, 'actual_first': trajectory.actual_advance,
    })
    panel['horizon'] = pd.cut(panel.days_to_release, [-np.inf, 0, 7, 21, 45, np.inf],
                              labels=['excluded', '1-7d', '8-21d', '22-45d', '46+d']).astype(str)
    return panel[panel.days_to_release > 0].copy()


def interval_metrics(frame, lo, hi, level=.9):
    finite = np.isfinite(frame[[lo,hi,'actual_advance']]).all(axis=1)
    valid = frame[finite & (frame[hi] >= frame[lo])]
    if valid.empty:
        return dict(expected=len(frame), n=0, coverage=None, width=None, interval_score=None)
    actual, lower, upper = valid.actual_advance, valid[lo], valid[hi]
    width = upper-lower
    score = width + 2/(1-level)*((lower-actual).clip(lower=0)+(actual-upper).clip(lower=0))
    return dict(expected=len(frame), n=len(valid), coverage=float(actual.between(lower,upper).mean()),
                width=float(width.mean()), interval_score=float(score.mean()))


def run(source, output):
    from labor.backtest.horizon_calibration import evaluate_panel
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    trajectory = pd.read_csv(source)
    panel = panel_from_trajectory(trajectory)
    intervals, probabilities, summary = evaluate_panel(
        panel, thresholds={'gdp': [{'key': f'gt_{v}', 'direction': 'gt', 'value': v} for v in (0.,1.,2.,3.)]}, windows=(None,12,24), min_history=12,
        score_start='2023-01-01', pooled_policy='last_pre_release')
    intervals.to_csv(output/'intervals.csv', index=False)
    probabilities.to_csv(output/'probabilities.csv', index=False)
    # Timing-only correction is kept separate from twelve-quarter warmup.
    timing = conditional_interval(trajectory)
    long_warmup = conditional_interval(trajectory, min_quarters=12)
    timing.to_csv(output/'conditional_timing.csv', index=False)
    long_warmup.to_csv(output/'conditional_12quarters.csv', index=False)
    samples = {'all': lambda d: d.days_to_release > 0,
               'ex_covid': lambda d: (d.days_to_release > 0)&~d.quarter.isin(['2020-Q1','2020-Q2','2020-Q3']),
               'since_2023': lambda d: (d.days_to_release > 0)&(d.quarter >= '2023-Q1')}
    comparison = {}
    for name, frame, lo, hi in [
        ('bootstrap',trajectory,'ci_lower','ci_upper'),
        ('legacy_conditional',trajectory,'ci_lower_cond','ci_upper_cond'),
        ('release_causal_conditional',timing,'ci_lower_cond','ci_upper_cond'),
        ('conditional_12quarters',long_warmup,'ci_lower_cond','ci_upper_cond')]:
        comparison[name] = {sample: interval_metrics(frame[mask(frame)],lo,hi) for sample,mask in samples.items()}
    report = {'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'data_policy':'Revised GDP predictors/components with approximate lags; first-release GDP outcomes. Conditional diagnostics are not the normally wired pooled OOS headline interval.',
              'interval_comparison':comparison,'horizon_evaluation':summary}
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(comparison,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'docs/gdp-hf-validation/baseline.csv')
    parser.add_argument('--output',type=Path,default=BACKTEST_DIR/'uncertainty/gdp')
    args=parser.parse_args();run(args.source,args.output)
