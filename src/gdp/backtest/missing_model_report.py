"""Saved-panel counterfactual for renormalizing available GDP model weights.

No model fitting, calibration reconstruction, network calls or production writes.
Saved bootstrap intervals remain unchanged: their mixture already normalized
weights when model draws were absent. Conditional bounds are additionally shifted
mechanically at fixed widths, without retraining any calibration state.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT
from shared.signal import _json_safe

INPUTS={
    'legacy_revised_lagged':ROOT/'results/backtest/gdp_hf/baseline.csv',
    'release_vintage':ROOT/'results/backtest/gdp_vintages/predictions.csv',
    'simulated_cadence':ROOT/'results/backtest/cadence/gdp/predictions.csv',
}


def correct_saved_panel(frame):
    """Correct only verified missing-Kalman/positive-weight rows; fail closed otherwise."""
    out=frame.copy()
    for col in ['nowcast','bridge','factor','kalman','bridge_weight','factor_weight','kalman_weight','actual_advance']:
        out[col]=pd.to_numeric(out[col],errors='raise')
    affected=(~np.isfinite(out.kalman)&np.isfinite(out.bridge)&np.isfinite(out.factor)&(out.kalman_weight>0))
    weights=out.loc[affected,['bridge_weight','factor_weight','kalman_weight']]
    if not np.isfinite(weights.to_numpy()).all() or (weights<0).any().any():
        raise ValueError('Affected model weights must be finite and nonnegative')
    denominator=out.bridge_weight+out.factor_weight
    if (denominator[affected]<=0).any():raise ValueError('No positive available model weight')
    expected=out.bridge_weight*out.bridge+out.factor_weight*out.factor
    if not np.allclose(out.loc[affected,'nowcast'],expected[affected],rtol=1e-9,atol=1e-9):
        raise ValueError('Stored point does not match legacy missing-Kalman weighted sum')
    out['affected']=affected
    out['corrected_nowcast']=out.nowcast
    out.loc[affected,'corrected_nowcast']=expected[affected]/denominator[affected]
    out['point_change']=out.corrected_nowcast-out.nowcast
    if {'ci_lower_cond','ci_upper_cond'}.issubset(out):
        out['ci_lower_cond_recentered']=out.ci_lower_cond+out.point_change
        out['ci_upper_cond_recentered']=out.ci_upper_cond+out.point_change
        out['conditional_original_midpoint_offset']=(out.ci_lower_cond+out.ci_upper_cond)/2-out.nowcast
    return out


def metrics(frame):
    rows=[]
    stress=frame.quarter.str.replace('-','',regex=False).isin(['2020Q1','2020Q2','2020Q3'])
    samples={'all':pd.Series(True,index=frame.index),'affected':frame.affected,
             'unaffected':~frame.affected,'excluding_covid':~stress,
             'since2023':frame.quarter>='2023','affected_excluding_covid':frame.affected&~stress}
    for sample,mask in samples.items():
        group=frame[mask&np.isfinite(frame.actual_advance)&np.isfinite(frame.nowcast)&np.isfinite(frame.corrected_nowcast)]
        for policy,column in [('stored','nowcast'),('renormalized','corrected_nowcast')]:
            error=group[column]-group.actual_advance
            rows.append({'sample':sample,'policy':policy,'n':len(group),'quarters':group.quarter.nunique(),
                         'mae':abs(error).mean(),'rmse':np.sqrt((error**2).mean()),'bias':error.mean()})
    return pd.DataFrame(rows)


def interval_metrics(frame):
    """Score retained intervals once, independently of changed point centers."""
    rows=[]
    for sample,mask in [('all',pd.Series(True,index=frame.index)),('affected',frame.affected),('unaffected',~frame.affected)]:
        for kind,lower,upper in [('bootstrap','ci_lower','ci_upper'),('conditional','ci_lower_cond','ci_upper_cond'),('conditional_mechanical_recenter','ci_lower_cond_recentered','ci_upper_cond_recentered')]:
            if lower not in frame or upper not in frame:continue
            g=frame[mask].copy();g=g[np.isfinite(g[lower])&np.isfinite(g[upper])&np.isfinite(g.actual_advance)]
            if (g[upper]<g[lower]).any():raise ValueError('Inverted saved interval')
            rows.append({'sample':sample,'interval':kind,'n':len(g),'coverage':((g[lower]<=g.actual_advance)&(g.actual_advance<=g[upper])).mean(),
                         'mean_width':(g[upper]-g[lower]).mean(),'policy':'mechanical_center_change_fixed_width_no_recalibration' if kind=='conditional_mechanical_recenter' else 'unchanged_saved_interval'})
    return pd.DataFrame(rows)


def run(output=ROOT/'results/backtest/gdp_missing_model_weights',inputs=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summaries={}
    for label,path in (inputs or INPUTS).items():
        path=Path(path)
        if not path.exists():
            summaries[label]={'status':'missing_input'};continue
        raw=pd.read_csv(path)
        eligible=pd.to_numeric(raw.days_to_release,errors='coerce')>0
        original=correct_saved_panel(raw)
        frame=original[eligible].copy()
        original_metrics=metrics(original)
        original_metrics.to_csv(output/f'{label}_original_grid_point_metrics.csv',index=False)
        frame.to_csv(output/f'{label}_counterfactual.csv',index=False)
        points=metrics(frame);intervals=interval_metrics(frame)
        points.to_csv(output/f'{label}_point_metrics.csv',index=False)
        intervals.to_csv(output/f'{label}_interval_metrics.csv',index=False)
        affected=frame[frame.affected]
        summaries[label]={'status':'scored','input':str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'input_rows':len(raw),'prerelease_rows':len(frame),
                          'affected_rows':len(affected),'affected_quarters':sorted(affected.quarter.unique().tolist()),
                          'maximum_absolute_point_change':float(abs(frame.point_change).max()),
                          'conditional_center_diagnostics':{'maximum_absolute_original_midpoint_offset':float(frame.conditional_original_midpoint_offset.abs().max()),'maximum_affected_midpoint_offset':float(frame.loc[frame.affected,'conditional_original_midpoint_offset'].abs().max()),'symmetric_about_original_point':bool(np.allclose(frame.conditional_original_midpoint_offset.dropna(),0,atol=1e-9))} if 'conditional_original_midpoint_offset' in frame else None,
                          'point_metrics':points.to_dict('records'),'interval_metrics':intervals.to_dict('records'),
                          'original_grid_point_metrics':original_metrics.to_dict('records'),
                          'original_grid_caveat':'Includes release-day/post-release rows; not the primary predictive cohort'}
    report={'panels':summaries,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'limitations':['Point-only saved-panel counterfactual, not a full model/weight learning replay.','Original saved intervals retained unchanged; additional conditional bounds shifted mechanically by point change at fixed widths. No recalibration or bootstrap resampling.','Legacy baseline uses revised inputs with assumed release lags; vintage/cadence panels have their own stricter input provenance.','Affected legacy rows span only four economic quarters; repeated forecast dates are not independent outcomes.','First-release actuals are the supplied actual_advance values from each original saved experiment.','Centering new historical calibration errors without refitting its causal calibration state would not establish calibrated production intervals.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/backtest/gdp_missing_model_weights');args=p.parse_args();run(args.output)
