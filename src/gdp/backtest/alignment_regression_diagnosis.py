"""Saved-frame attribution of GDP point-model and weight changes; no tuning."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gdp.models.ensemble import EnsembleCombiner
from shared.paths import ROOT, BACKTEST_DIR
from shared.signal import _json_safe


def combine(points, weights):
    """Freeze pre-#16 semantics solely to reproduce archived attribution inputs."""
    ensemble=EnsembleCombiner()
    for name in ('bridge','factor','kalman'):
        setattr(ensemble,name+'_weight',float(weights[name+'_weight']))
    if np.isfinite(points['kalman']):
        return ensemble.combine_three(points['bridge'],points['factor'],points['kalman'])
    bridge, factor = points['bridge'], points['factor']
    if np.isnan(bridge):
        return factor
    if np.isnan(factor):
        return bridge
    return weights['bridge_weight'] * bridge + weights['factor_weight'] * factor


def stats(values, actual):
    errors=np.asarray(values,float)-np.asarray(actual,float);good=np.isfinite(errors);error=errors[good]
    return {'n':int(good.sum()),'missing':int((~good).sum()),'mae':float(abs(error).mean()),
            'rmse':float(np.sqrt((error**2).mean())),'bias':float(error.mean())}


def run(baseline_path, integrated_path, output):
    baseline=pd.read_csv(baseline_path).sort_values(['quarter','ref_date']).reset_index(drop=True)
    current=pd.read_csv(integrated_path).sort_values(['quarter','ref_date']).reset_index(drop=True)
    pd.testing.assert_frame_equal(baseline[['quarter','ref_date']],current[['quarter','ref_date']])
    np.testing.assert_allclose(baseline.actual_advance,current.actual_advance)
    rows=[]
    for (_,old),(_,new) in zip(baseline.iterrows(),current.iterrows()):
        record={'quarter':old.quarter,'ref_date':old.ref_date,'days_to_release':old.days_to_release,
                'actual':old.actual_advance,'old_points_old_weights':combine(old,old),
                'new_points_old_weights':combine(new,old),'new_points_new_weights':combine(new,new),
                'old_points_new_weights':combine(old,new)}
        for model in ('bridge','factor','kalman'):
            record['old_'+model]=old[model];record['new_'+model]=new[model]
            record['old_'+model+'_weight']=old[model+'_weight'];record['new_'+model+'_weight']=new[model+'_weight']
        rows.append(record)
    pairs=pd.DataFrame(rows)
    old_delta=float(abs(pairs.old_points_old_weights-baseline.nowcast).max())
    new_delta=float(abs(pairs.new_points_new_weights-current.nowcast).max())
    assert old_delta<1e-10 and new_delta<1e-10, (old_delta,new_delta)
    rows=[];windows={}
    for window,mask in {'since_2023':(pairs.days_to_release>0)&(pairs.quarter>='2023-Q1'),
                        'since_2025':(pairs.days_to_release>0)&(pairs.quarter>='2025-Q1'),
                        'pre_2023':(pairs.days_to_release>0)&(pairs.quarter<'2023-Q1')&~pairs.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])}.items():
        frame=pairs.loc[mask];comparison={};component_changes={}
        for kind in ('old_points_old_weights','new_points_old_weights','new_points_new_weights','old_points_new_weights'):
            comparison[kind]=stats(frame[kind],frame.actual)
            rows.append({'window':window,'method':kind,**comparison[kind]})
        for model in ('bridge','factor','kalman'):
            common=np.isfinite(frame['old_'+model])&np.isfinite(frame['new_'+model])
            component_changes[model]={'common_dates':int(common.sum()),
                'old_common':stats(frame.loc[common,'old_'+model],frame.loc[common,'actual']),
                'new_common':stats(frame.loc[common,'new_'+model],frame.loc[common,'actual']),
                'old_missing':int((~np.isfinite(frame['old_'+model])).sum()),
                'new_missing':int((~np.isfinite(frame['new_'+model])).sum()),
                'mean_old_stored_weight':float(frame['old_'+model+'_weight'].mean()),
                'mean_new_stored_weight':float(frame['new_'+model+'_weight'].mean()),
                'mean_abs_point_change':float(abs(frame.loc[common,'new_'+model]-frame.loc[common,'old_'+model]).mean())}
        windows[window]={'dates':len(frame),'quarters':frame.quarter.nunique(),'ensemble_screens':comparison,'components':component_changes}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    pairs.to_csv(output/'pairs.csv',index=False);pd.DataFrame(rows).to_csv(output/'summary.csv',index=False)
    report={'purpose':'Saved-frame attribution only: no refits, tuning or promotion. Weight/point interactions are order-dependent; screens are not causal explanations.',
            'inputs':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (baseline_path,integrated_path)},
            'legacy_headline_reproduction_max_delta':old_delta,'integrated_headline_reproduction_max_delta':new_delta,
            'missing_model_semantics':'Finite Kalman uses combine_three with availability renormalization; unavailable Kalman uses frozen pre-#16 unnormalized weights only for archived attribution; current engine is corrected.',
            'windows':windows}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    print(pd.DataFrame(rows).to_string(index=False));return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'docs/gdp-hf-validation/baseline.csv')
    parser.add_argument('--integrated',type=Path,default=BACKTEST_DIR/'gdp_alignment/initial_integrated/integrated.csv')
    parser.add_argument('--output',type=Path,default=BACKTEST_DIR/'gdp_alignment/regression_diagnosis')
    args=parser.parse_args();run(args.baseline,args.integrated,args.output)
