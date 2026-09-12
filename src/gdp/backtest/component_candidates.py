"""Small, economically specified component experiments using existing releases.

Screen changed bridges with factor/Kalman forecasts and ensemble weights held
at the item-5 baseline. This isolates component changes; a selected specification
must still pass a full replay with refitted weights/intervals before promotion.
"""
from __future__ import annotations
from copy import deepcopy
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from shared.paths import ROOT, BACKTEST_DIR, DATA_PROC
from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.data.transforms import build_bridge_quarterly, bridge_release_audit
from gdp.backtest.nowcast_trajectory import _mask_monthly, _mask_daily, _bridge_panel
from gdp.nowcast.hf_adjust import build_hf_quarterly, component_feature_map, HFAdjuster

CANDIDATES = {'net_exports': ('trade_balance','trade_balance_change'),
              'inventories': ('mfg_inventories','distribution_inventory_acceleration'),
              'pce_goods': ('retail_sales','real_pce_qoq_saar')}


def candidate_config(config, keys):
    out=deepcopy(config)
    for key in keys:
        old,new=CANDIDATES[key]
        for pred in out['components'][key]['model']['predictors']:
            if pred['name']==old:
                # Removing a direct bridge predictor must not stop fetching the
                # underlying series still consumed by factor/legacy models.
                if pred.get('fred_id'):
                    out.setdefault('additional_fred_series', {}).setdefault(old, {
                        'id':pred['fred_id'], 'freq':'monthly', 'transform':pred.get('transform','level'),
                        'notes':'Retained existing raw series for factor and legacy model inputs'})
                pred.clear();pred.update(name=new,lag=0,source="quarterly_release")
    return out


def metrics(errors):
    errors=pd.to_numeric(errors,errors='coerce');errors=errors[np.isfinite(errors)]
    return {'n':len(errors),'mae':float(errors.abs().mean()),'rmse':float(np.sqrt((errors**2).mean())), 'bias':float(errors.mean())}


def run():
    folder=BACKTEST_DIR/'gdp_components'
    baseline=pd.read_csv(folder/'baseline.csv',parse_dates=['ref_date'])
    monthly=pd.read_csv(DATA_PROC/'gdp_monthly.csv',index_col='date',parse_dates=True)
    actuals=pd.read_csv(DATA_PROC/'gdp_quarterly.csv',index_col='date',parse_dates=True)
    releases=pd.read_csv(BACKTEST_DIR/'release_scorecards/gdp_advance_refreshed.csv',index_col='date',parse_dates=True)
    releases.advance_release_date=pd.to_datetime(releases.advance_release_date)
    baseline_config = subprocess.check_output(['git','show','1980563:src/gdp/config/gdp_components.yaml'], cwd=ROOT, text=True)
    (folder/'baseline_config.yaml').write_text(baseline_config)
    config=yaml.safe_load(baseline_config)
    daily_config=yaml.safe_load((ROOT/'src/gdp/config/daily_sources.yaml').read_text())
    daily=pd.read_parquet(DATA_PROC/'gdp_daily_hf.parquet')
    hfq=build_hf_quarterly(daily,daily_config);fmap=component_feature_map(daily_config)
    excludes=config['meta']['exclude_quarters']
    records=[]
    for key in CANDIDATES:
        spec=candidate_config(config,[key])
        cfg=ComponentConfig.from_yaml(key,spec['components'][key])
        fit_key=None
        for row in baseline.itertuples():
            Q=pd.Period(row.quarter.replace('-Q','Q'),freq='Q').start_time
            monthly_mask=_mask_monthly(monthly,row.ref_date)
            monthly_mask=monthly_mask.loc[monthly_mask.index<Q+pd.offsets.QuarterBegin(startingMonth=1)]
            panel=build_bridge_quarterly(monthly_mask).join(actuals,how='left')
            known=(releases.advance_release_date.reindex(panel.index)<row.ref_date)&(panel.index<Q)
            targets=[c for c in actuals if c.endswith('_growth')]
            panel.loc[~known,targets]=np.nan
            end=panel.index[known].max();current_key=(Q,end,monthly_mask.index.max())
            if current_key!=fit_key:
                model=BridgeModel(cfg,exclude_quarters=excludes)
                fitted=model.fit(panel,str(end))
                adjuster=HFAdjuster(ridge_alpha=5.0).fit(hfq,{key:model.residuals_clean},fmap,exclude_quarters=excludes,train_end=str(end)) if fitted else None
                fit_key=current_key
            fc=model.forecast_one(panel,Q) if fitted else np.nan
            base_fc=fc
            if adjuster is not None:
                known_hf=build_hf_quarterly(_mask_daily(daily,row.ref_date),daily_config)
                if Q in known_hf.index:
                    adjusted,_,_=adjuster.adjust({key:fc},known_hf.loc[Q]);fc=adjusted[key]
            previous=json.loads(row.component_forecasts)[key]
            scale=1. if cfg.is_contribution else cfg.weight
            weight=row.bridge_weight
            # Match the existing daily engine exactly: its two-model path uses
            # stored weights directly even when Kalman has a nonzero weight.
            # The normalization discrepancy is recorded as a separate backlog item.
            actual=float(actuals.loc[Q,key+'_growth'])
            records.append({'component':key,'quarter':row.quarter,'ref_date':row.ref_date,'days_to_release':row.days_to_release,
                            'baseline_component':previous,'candidate_component':fc,'candidate_base':base_fc,'actual_revised':actual,
                            'baseline_component_error_pp':scale*(previous-actual),'candidate_component_error_pp':scale*(fc-actual),
                            'baseline_bridge':row.bridge,'candidate_bridge':row.bridge+scale*(fc-previous),
                            'baseline_ensemble':row.nowcast,'candidate_ensemble':row.nowcast+weight*scale*(fc-previous),
                            'actual_advance':row.actual_advance,'fitted':fitted,'fallback':model._using_fallback,
                            'input_audit':json.dumps(bridge_release_audit(monthly_mask,Q))})
        print(f'{key}: screened {len(baseline)} dates',flush=True)
    result=pd.DataFrame(records);result.to_csv(folder/'candidate_screen.csv',index=False)
    summary={'policy':'publication-lag, revised input/component diagnostic; baseline factor/Kalman/weights held fixed','candidates':{}}
    for key,group in result.groupby('component'):
        summary['candidates'][key]={}
        for label,mask in [('all',pd.Series(True,index=group.index)),('ex_covid',~group.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])),('development_2016_2022',(group.quarter<'2023-Q1')&~group.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])),('since_2023',group.quarter>='2023-Q1')]:
            part=group[mask & (group.days_to_release>0)]
            valid=part[['baseline_component','candidate_component']].notna().all(axis=1)
            common=part[valid]
            summary['candidates'][key][label]={'attempted':len(part),'common':len(common),
                'baseline_component':metrics(common.baseline_component_error_pp),'candidate_component':metrics(common.candidate_component_error_pp),
                'baseline_ensemble':metrics(common.baseline_ensemble-common.actual_advance),'candidate_ensemble':metrics(common.candidate_ensemble-common.actual_advance)}
    (folder/'candidate_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
