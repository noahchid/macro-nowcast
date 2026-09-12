"""Pair completed vintage/revised-value runs and summarize source/fallback gaps."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gdp.backtest.vintage_replay import score_comparison
from gdp.nowcast.calibration import conditional_interval
from gdp.backtest.integrated_alignment_report import interval_metrics, point_metrics
from shared.signal import _json_safe

root=Path('results/backtest/gdp_vintages')
paths={'vintage':root/'predictions.csv','revised_available':root/'revised_available/predictions.csv',
       'lag_baseline':Path('results/backtest/gdp_alignment/integrated.csv')}
frames={name:pd.read_csv(path).sort_values(['quarter','ref_date']).reset_index(drop=True) for name,path in paths.items()}
control=score_comparison(frames['revised_available'],frames['vintage'])
# score_comparison uses historical baseline labels; rename explicitly here.
for item in control.values():item['revised_values_on_vintage_available_dates']=item.pop('revised_lag_baseline')
rows=[];missing_sources=[];fallbacks=[]
for name,frame in frames.items():
    for model in ['bridge','factor','kalman','nowcast']:
        for window,mask in {'all':frame.days_to_release>0,'since_2023':(frame.days_to_release>0)&(frame.quarter>='2023-Q1'),
                           'excluding_covid':(frame.days_to_release>0)&~frame.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])}.items():
            rows.append({'policy':name,'model':model,'window':window,**point_metrics(frame.loc[mask],model)})
    if name!='vintage':continue
    for row in frame.itertuples():
        audit=json.loads(row.source_audit) if isinstance(row.source_audit,str) else {}
        for source in audit.get('sources',[]):
            if source['status']!='available':missing_sources.append({'quarter':row.quarter,'ref_date':row.ref_date,**source})
        status=json.loads(row.fit_status) if isinstance(row.fit_status,str) else {}
        for component in status.get('bridge_ar_fallbacks',[]):fallbacks.append({'quarter':row.quarter,'ref_date':row.ref_date,'component':component})
pd.DataFrame(rows).to_csv(root/'model_summary.csv',index=False)
pd.DataFrame(missing_sources).to_csv(root/'unavailable_sources.csv',index=False)
pd.DataFrame(fallbacks).to_csv(root/'bridge_ar_fallbacks.csv',index=False)
intervals={};calibrated={name:conditional_interval(frame) for name,frame in frames.items()}
for window,mask in {'prerelease':frames['vintage'].days_to_release>0,
                   'since_2023':(frames['vintage'].days_to_release>0)&(frames['vintage'].quarter>='2023-Q1')}.items():
    valid=mask.copy()
    for frame in calibrated.values():valid &= np.isfinite(frame.ci_lower_cond)&np.isfinite(frame.ci_upper_cond)&(frame.ci_lower_cond<=frame.ci_upper_cond)
    intervals[window]={'paired_dates':int(valid.sum()),**{name:interval_metrics(frame.loc[valid],'_cond') for name,frame in calibrated.items()}}
report={'purpose':'Post-fit common-grid revision comparison; revised-value policy is retrospective, not an available historical forecast.',
        'input_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()},
        'postprocess_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'revision_comparison':control,'causal_conditional90':intervals,
        'unavailable_source_rows':len(missing_sources),'ar_fallbacks':len(fallbacks)}
(root/'comparison.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
print(json.dumps(_json_safe(control['since_2023']),indent=2))
