"""Compare prespecified component candidates on identical pre-release dates."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gdp.backtest.component_candidates import metrics
from shared.paths import BACKTEST_DIR


def run():
    folder=BACKTEST_DIR/'gdp_components'
    names=['baseline','trade','trade_goods']
    if (folder/'selected.csv').exists(): names.append('selected')
    frames={name:pd.read_csv(folder/f'{name}.csv',parse_dates=['ref_date']) for name in names}
    keys=['quarter','ref_date']
    common=frames['baseline'][keys]
    for frame in frames.values():common=common.merge(frame[keys],on=keys,validate='one_to_one')
    summary={'data_policy':'revised component/predictor inputs with approximate release lags; same pre-release dates; no prospective claim',
             'common_grid_dates':len(common),'experiments':{}}
    for name,frame in frames.items():
        frame=frame.merge(common,on=keys,validate='one_to_one')
        frame=frame[frame.days_to_release>0]
        sets={'all':frame,'ex_covid':frame[~frame.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])],
              'since_2023':frame[frame.quarter>='2023-Q1']}
        summary['experiments'][name]={}
        for sample,part in sets.items():
            stats={'ensemble':metrics(part.nowcast-part.actual_advance),'bridge':metrics(part.bridge-part.actual_advance),
                   'quarters':part.quarter.nunique(),
                   'final_per_quarter':metrics((last:=part.sort_values('ref_date').groupby('quarter').tail(1)).nowcast-last.actual_advance),
                   'missing_components':int((part.bridge_components_available<part.bridge_components_expected).sum())}
            for label,lo,hi in [('bootstrap','ci_lower','ci_upper'),('conditional','ci_lower_cond','ci_upper_cond')]:
                valid=part[[lo,hi,'actual_advance']].dropna()
                stats[label]={'n':len(valid),'coverage':float(((valid.actual_advance>=valid[lo])&(valid.actual_advance<=valid[hi])).mean()),'mean_width':float((valid[hi]-valid[lo]).mean())}
            stats['horizons']={}
            for label,mask in [('1-7d',part.days_to_release.between(1,7)),('8-21d',part.days_to_release.between(8,21)),('22-45d',part.days_to_release.between(22,45)),('46+d',part.days_to_release>=46)]:
                selected=part[mask];stats['horizons'][label]=metrics(selected.nowcast-selected.actual_advance)
            summary['experiments'][name][sample]=stats
    if 'selected' in frames:
        joined=frames['baseline'].merge(frames['selected'],on=keys,suffixes=('_base','_selected'),validate='one_to_one')
        joined=joined[(joined.days_to_release_base>0)&~joined.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])].copy()
        joined['delta']=(joined.nowcast_selected-joined.actual_advance_selected).abs()-(joined.nowcast_base-joined.actual_advance_base).abs()
        clusters=joined.groupby('quarter').delta.agg(['sum','count'])
        rng=np.random.default_rng(42)
        indices=rng.integers(0,len(clusters),size=(5000,len(clusters)))
        changes=clusters['sum'].to_numpy()[indices].sum(axis=1)/clusters['count'].to_numpy()[indices].sum(axis=1)
        summary['paired_quarter_bootstrap']={'quarters':len(clusters),'draws':5000,'seed':42,
            'mae_change_selected_minus_baseline':float(joined.delta.mean()),
            'descriptive_90pct_interval':np.quantile(changes,[.05,.95]).tolist(),
            'limitation':'Quarter-cluster sampling is descriptive; candidate selection and revised inputs are not corrected.'}
    summary['sha256']={name:hashlib.sha256((folder/f'{name}.csv').read_bytes()).hexdigest() for name in names}
    (folder/'experiment_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
