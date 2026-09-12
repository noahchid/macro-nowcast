"""No-refit paired integrated GDP replay comparison with causal interval parity."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT, BACKTEST_DIR
from shared.signal import _json_safe
from gdp.nowcast.calibration import conditional_interval


def verify(path):
    path=Path(path);manifest=json.loads(path.with_suffix('.manifest.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['trajectory_sha256'], 'Trajectory hash mismatch'
    for name,digest in manifest['sha256_inputs'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, f'Input hash mismatch: {name}'
    for name,digest in manifest.get('sha256_code',{}).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, f'Code hash mismatch: {name}'
    return manifest


def interval_metrics(frame, suffix=''):
    lo=pd.to_numeric(frame['ci_lower'+suffix],errors='coerce').to_numpy()
    hi=pd.to_numeric(frame['ci_upper'+suffix],errors='coerce').to_numpy()
    actual=frame.actual_advance.to_numpy()
    valid=np.isfinite(lo)&np.isfinite(hi)&np.isfinite(actual)&(lo<=hi)
    low,high,y=lo[valid],hi[valid],actual[valid]
    width=high-low
    score=width+20*(low-y)*(y<low)+20*(y-high)*(y>high)
    return {'n':int(valid.sum()),'missing_or_invalid':int((~valid).sum()),
            'coverage_90':float(((y>=low)&(y<=high)).mean()) if len(y) else None,
            'mean_width':float(width.mean()) if len(y) else None,
            'mean_interval_score_90':float(score.mean()) if len(y) else None}


def point_metrics(frame,column='nowcast'):
    errors=frame[column].to_numpy()-frame.actual_advance.to_numpy()
    valid=np.isfinite(errors);e=errors[valid]
    return {'n':int(valid.sum()),'missing':int((~valid).sum()),'mae':float(abs(e).mean()),
            'rmse':float(np.sqrt((e*e).mean())),'bias':float(e.mean())}


def paired_quarter_bootstrap(baseline,integrated,n_draws=5000):
    pair=pd.DataFrame({'quarter':baseline.quarter.to_numpy(),
        'delta':abs(integrated.nowcast.to_numpy()-integrated.actual_advance.to_numpy())-
                abs(baseline.nowcast.to_numpy()-baseline.actual_advance.to_numpy())})
    pair=pair[np.isfinite(pair.delta)].groupby('quarter').delta.agg(['sum','count'])
    if len(pair)<2:return {'n_quarters':len(pair),'ci95':None}
    rng=np.random.default_rng(42);sample=rng.integers(len(pair),size=(n_draws,len(pair)))
    changes=pair['sum'].to_numpy()[sample].sum(axis=1)/pair['count'].to_numpy()[sample].sum(axis=1)
    return {'n_quarters':len(pair),'delta_mae_integrated_minus_baseline':float(pair['sum'].sum()/pair['count'].sum()),
            'ci95':np.quantile(changes,[.025,.975]).tolist(),'draws':n_draws,'seed':42,
            'method':'Resample whole paired quarters; date-weighted MAE within each resampled panel. Development diagnostic, not untouched holdout inference.'}


def run(baseline_path,integrated_path,output):
    baseline_manifest=verify(baseline_path);integrated_manifest=verify(integrated_path)
    baseline=pd.read_csv(baseline_path);integrated=pd.read_csv(integrated_path)
    keys=['quarter','ref_date']
    assert not baseline.duplicated(keys).any() and not integrated.duplicated(keys).any()
    baseline=baseline.sort_values(keys).reset_index(drop=True);integrated=integrated.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(baseline[keys],integrated[keys])
    np.testing.assert_array_equal(baseline.days_to_release,integrated.days_to_release)
    np.testing.assert_allclose(baseline.actual_advance,integrated.actual_advance,equal_nan=True)
    # Apply exactly the current item8 release-causal policy to BOTH panels;
    # preserve original benchmark CSV and its older conditional columns on disk.
    baseline=conditional_interval(baseline);integrated=conditional_interval(integrated)
    eligible=baseline.days_to_release>0
    excludes=yaml.safe_load((ROOT/'src/gdp/config/gdp_components.yaml').read_text())['meta']['exclude_quarters']
    covid=[f'{pd.Timestamp(q).year}-Q{pd.Timestamp(q).quarter}' for q in excludes]
    windows={'all_prerelease':eligible,'ex_covid':eligible&~baseline.quarter.isin(covid),
             'development_before_2023':eligible&(baseline.quarter<'2023-Q1')&~baseline.quarter.isin(covid),
             'since_2023':eligible&(baseline.quarter>='2023-Q1'),
             'since_2025':eligible&(baseline.quarter>='2025-Q1'),
             'covid':eligible&baseline.quarter.isin(covid)}
    comparison={}
    for label,mask in windows.items():
        left,right=baseline.loc[mask],integrated.loc[mask]
        summary={'dates':len(left),'quarters':left.quarter.nunique()}
        for name,frame in [('baseline',left),('integrated',right)]:
            summary[name]={'point':point_metrics(frame),'bridge':point_metrics(frame,'bridge'),
                'bootstrap90':interval_metrics(frame),'causal_conditional90':interval_metrics(frame,'_cond'),
                'kalman_available':int(np.isfinite(frame.kalman).sum()),
                'missing_components':int((frame.bridge_components_expected-frame.bridge_components_available).sum()),
                'dates_with_missing_components':int((frame.bridge_components_available<frame.bridge_components_expected).sum()),
                'conditional_status_counts':frame.conditional_status.value_counts().to_dict()}
        summary['paired_quarter_bootstrap']=paired_quarter_bootstrap(left,right)
        comparison[label]=summary
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    report={'purpose':'Integrated production-policy/alignment replay comparison on reused development data; revised inputs and publication-lag masks, not genuine historical vintages.',
        'matched_grid_rows':len(baseline),'timing_excluded_rows':int((~eligible).sum()),
        'baseline_code_hash_status':'verified' if baseline_manifest.get('sha256_code') else 'not_recorded_in_legacy_manifest',
        'integrated_code_hash_status':'verified' if integrated_manifest.get('sha256_code') else 'not_recorded',
        'baseline_manifest':baseline_manifest,'integrated_manifest':integrated_manifest,
        'conditional_policy_sha256':hashlib.sha256((ROOT/'src/gdp/nowcast/calibration.py').read_bytes()).hexdigest(),
        'conditional_policy':'Both panels recomputed with current release-causal item8 function; minimum12rows and1quarter remain legacy defaults, no conformal guarantee.',
        'windows':comparison}
    output.write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    lines=['# Integrated GDP alignment/policy comparison','',
       f'{len(baseline)} matched dates; {int((~eligible).sum())} same-day/post-release dates excluded from metrics. Conditional intervals recomputed identically under current release-causal policy.','',
       '| Window | Dates / quarters | Headline MAE baseline → integrated | Bootstrap coverage baseline → integrated | Conditional coverage baseline → integrated |',
       '| --- | ---: | ---: | ---: | ---: |']
    for label,score in comparison.items():
        old,new=score['baseline'],score['integrated']
        lines.append(f"| {label} | {score['dates']} / {score['quarters']} | {old['point']['mae']:.3f} → {new['point']['mae']:.3f} | {old['bootstrap90']['coverage_90']:.1%} → {new['bootstrap90']['coverage_90']:.1%} | {old['causal_conditional90']['coverage_90']:.1%} → {new['causal_conditional90']['coverage_90']:.1%} |")
    lines+=['','Full JSON retains RMSE, bias, interval widths/scores, missing components, Kalman availability, hashes and paired quarter bootstrap uncertainty. Reused development comparisons are not independent holdout evidence.']
    output.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines));return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'docs/gdp-hf-validation/baseline.csv')
    parser.add_argument('--integrated',type=Path,default=BACKTEST_DIR/'gdp_alignment/integrated.csv')
    parser.add_argument('--output',type=Path,default=BACKTEST_DIR/'gdp_alignment/integrated_report.json')
    args=parser.parse_args();run(args.baseline,args.integrated,args.output)
