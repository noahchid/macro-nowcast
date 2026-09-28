"""Matched frozen/expanding/rolling inflation fits; isolated research artifacts."""
import hashlib
import json

import numpy as np
import pandas as pd

from inflation.data.transforms import compute_all_residuals
from inflation.data.calendar import CALENDAR_POLICY
from inflation.forecast.forecaster import Forecaster
from inflation.models.aggregator import Aggregator, CORE_DEFINITION
from inflation.models.model_registry import load_config,build_item_configs
from inflation.models.training_policy import fit_with_policy,policy_identity
from inflation.backtest.basket_validation import metrics
from shared.calibration import Calibrator,ErrorStore
from shared.paths import ROOT

OUTPUT=ROOT/'results/backtest/inflation_training_v1'
POLICIES={'frozen_2022':{'policy':'frozen','cutoff':'2022-12-01'},
          'expanding':{'policy':'expanding'},'rolling_60':{'policy':'rolling','months':60},
          'rolling_120':{'policy':'rolling','months':120}}


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/processed/inflation_monthly.csv'
    config=load_config(); macro=pd.read_csv(source,index_col='date',parse_dates=True)
    macro=compute_all_residuals(macro,config)
    items=build_item_configs(config)
    last=macro.cpi_yoy.dropna().index[-1]-pd.DateOffset(months=1)
    origins=pd.date_range('2019-01-01',last,freq='MS')
    summaries=[]; all_forecasts={}; receipts=[]
    for name,spec in POLICIES.items():
        rows=[]; item_rows=[]; frozen_models=None; frozen_receipt=None
        for number,origin in enumerate(origins):
            # After the frozen cutoff the fit is identical; reuse it explicitly.
            if name=='frozen_2022' and origin>pd.Timestamp(spec['cutoff']) and frozen_models is not None:
                models=frozen_models;receipt={**frozen_receipt,'forecast_origin':str(origin.date())}
            else:
                models,receipt=fit_with_policy(config,macro,origin,spec)
                if name=='frozen_2022' and origin>=pd.Timestamp(spec['cutoff']):
                    frozen_models,frozen_receipt=models,receipt
            receipts.append({'policy_name':name,**receipt})
            fc=Forecaster(models,Aggregator(items,config['groups'])).forecast_with_intervals(macro.loc[:origin],horizon=3,n_boot=1000)
            for h,(date,pred) in enumerate(fc.iterrows(),1):
                if date not in macro.index or pd.isna(macro.loc[date,'cpi_yoy']): continue
                row={'research_only':True,'train_end':origin,'forecast_date':date,'horizon':h,'training_policy':name,
                     'training_policy_id':receipt['policy_id'],'fit_end':receipt['requested_end'],
                     'basket_version':'legacy_17','core_definition':CORE_DEFINITION,'calendar_policy':CALENDAR_POLICY}
                for target,column in [('headline','cpi_yoy'),('core','core_cpi_yoy')]:
                    row.update({f'predicted_{target}':pred[target+'_fc'],f'actual_{target}':macro.loc[date,column],
                                f'{target}_lower':pred[target+'_fc_lower'],f'{target}_upper':pred[target+'_fc_upper']})
                rows.append(row)
                for key,item in items.items():
                    item_rows.append({'train_end':origin,'forecast_date':date,'horizon':h,'item':key,
                                      'forecast':pred[key+'_fc'],'actual':macro.loc[date,item.target_col],
                                      'using_fallback':models[key]._using_fallback,'fitted':models[key].model is not None,
                                      'training_policy':name})
            if (number+1)%24==0 or number==len(origins)-1:
                print(f'{name}: {number+1}/{len(origins)} origins',flush=True)
        forecasts=pd.DataFrame(rows)
        all_forecasts[name]=forecasts
        forecasts.to_csv(OUTPUT/f'{name}_forecasts.csv',index=False)
        item_frame=pd.DataFrame(item_rows);item_frame.to_csv(OUTPUT/f'{name}_items.csv',index=False)
        summaries.extend([{**r,'policy':name} for r in metrics(forecasts,forecast=True)])
        # Rebuild errors in isolated policy-specific files, including all stress
        # periods. Calibration excludes legacy COVID window for comparison only.
        errors=[]; cal_meta={}
        for target in ['headline','core']:
            frame=pd.DataFrame({'date':forecasts.forecast_date,'horizon':forecasts.horizon,
                                'error':forecasts['actual_'+target]-forecasts['predicted_'+target]})
            store=ErrorStore(frame,exclude_windows=[('2020-03-01','2021-06-01')])
            identity=policy_identity(config,spec)
            cal=Calibrator(store=store,use_vol=True,meta={'training_policy_id':identity,'research_only':True})
            cal_meta[target]={'n_errors':store.n(),'policy_id':identity,'illustrative_interval_at_3_h1':cal.interval(3.,1)}
            errors.append(store.frame.assign(target=target,training_policy_id=identity))
        pd.concat(errors).to_csv(OUTPUT/f'{name}_research_errors.csv',index=False)
        (OUTPUT/f'{name}_calibration.json').write_text(json.dumps(cal_meta,indent=2)+'\n')
    keys=['train_end','forecast_date','horizon']
    baseline=all_forecasts['frozen_2022'][keys]
    for frame in all_forecasts.values(): pd.testing.assert_frame_equal(baseline,frame[keys])
    pd.DataFrame(summaries).to_csv(OUTPUT/'aggregate_summary.csv',index=False)
    item_summary=[]
    for name in POLICIES:
        frame=pd.read_csv(OUTPUT/f'{name}_items.csv',parse_dates=['forecast_date'])
        for window,start,end in [('all','2019-01-01','2100-01-01'),('since2023','2023-01-01','2100-01-01'),('shock2020_2021','2020-01-01','2021-12-31')]:
            for (key,h),group in frame[frame.forecast_date.between(start,end)].groupby(['item','horizon']):
                error=group.forecast-group.actual
                item_summary.append(dict(policy=name,window=window,item=key,horizon=int(h),n=int(error.notna().sum()),
                                         mae=error.abs().mean(),bias=error.mean(),fallback_share=group.using_fallback.mean()))
    pd.DataFrame(item_summary).to_csv(OUTPUT/'item_summary.csv',index=False)
    (OUTPUT/'fit_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n')
    files=[source,*sorted((ROOT/'src/inflation').rglob('*.py')),*sorted((ROOT/'src/inflation/config').glob('*.yaml')),
           ROOT/'src/shared/ridge_fit.py',ROOT/'src/shared/calibration.py']
    report={'research_only':True,'production_promoted':False,'paired_rows':len(baseline),'policies':POLICIES,
            'summary':summaries,'limitations':[
                'Latest revised cached data; monthly observation cutoffs, not release-vintage daily evidence.',
                'Frozen cutoff is clipped to each origin; before 2023 it equals expanding, avoiding future-fit leakage.',
                'The default legacy 17 basket is unchanged. The index-consistent 16-item basket remains gated under #42.',
                'Bootstrap intervals retain current independent-item assumptions; rebuilt research error stores are not prospective calibration tests.',
                'No production model, calibration source, forecast or signal is overwritten.'],
            'hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(pd.DataFrame(summaries).query("window == 'since2023' and horizon == 1").to_string(index=False))


if __name__=='__main__': run()
