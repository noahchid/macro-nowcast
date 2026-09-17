"""Government fallback screen and paired full GDP replay from cached vintages.

Research only: no production models, configuration, source caches or live data
are written. Fiscal predictors retain native quarterly frequency.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT
from shared.signal import _json_safe
from gdp.data.vintage_inputs import GDPVintageInputs
from gdp.data.transforms import build_bridge_quarterly
from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.backtest.source_contract_report import first_government_growth

OUTPUT=ROOT/'results/backtest/government_validation'


def candidates(config):
    employment={'name':'gov_employment','transform':'mom','lag':0}
    fiscal={'name':'federal_expenditures','freq':'quarterly','transform':'qoq','lag':1,'max_carry_quarters':1}
    ar={'name':'_ar1','lag':1}
    return {'primary':replace(config,release_fallback_predictors=[]),
            'employment_ar_backup':replace(config,release_fallback_predictors=[employment,ar]),
            'lagged_fiscal_backup':replace(config,release_fallback_predictors=[employment,fiscal,ar]),
            'ar_backup':replace(config,release_fallback_predictors=[ar])}


def baselines(panel, quarter):
    series=panel.loc[panel.index<quarter,'government_growth'].asfreq('QS')
    # Do not bridge missing calendar quarters when forming the mean.
    last=series.iloc[-1] if len(series) else np.nan
    recent=series.tail(4)
    mean=recent.mean() if len(recent)==4 and np.isfinite(recent).all() else np.nan
    finite=series.dropna()
    released_last=released_mean=np.nan
    if len(finite) and quarter.to_period('Q').ordinal-finite.index[-1].to_period('Q').ordinal<=2:
        released_last=finite.iloc[-1]
        window=series.loc[:finite.index[-1]].tail(4)
        if len(window)==4 and np.isfinite(window).all(): released_mean=window.mean()
    return {'last_growth':last,'mean4':mean,'last_released_bounded':released_last,
            'released_mean4_bounded':released_mean,'zero_growth':0.}


def component_forecasts(panel,quarter,train_end,config,exclude_quarters=None):
    rows=[]
    for name,cfg in candidates(config).items():
        model=BridgeModel(cfg,exclude_quarters=exclude_quarters)
        fitted=model.fit(panel,str(train_end))
        point=model.forecast_one(panel,quarter) if fitted else np.nan
        rows.append({'policy':name,'forecast':point,'fallback_used':model.last_release_fallback,
                     'fit_ok':fitted,'ar_only_fit':model._using_fallback,
                     'training_rows':len(model.residuals),'feature_audit':json.dumps(_json_safe(model.last_feature_audit))})
    for name,point in baselines(panel,quarter).items():
        rows.append({'policy':name,'forecast':point,'fallback_used':False,'fit_ok':True,
                     'ar_only_fit':False,'training_rows':0,'feature_audit':'[]'})
    return rows


def component_metrics(rows):
    d=rows.copy();d['error']=d.forecast-d.actual_first;result=[]
    pivot=d.pivot(index=['quarter','ref_date'],columns='policy',values='forecast')
    windows={'all':d.quarter.notna(),'before2023':d.quarter<'2023-Q1','since2023':d.quarter>='2023-Q1',
             'since2025':d.quarter>='2025-Q1','2020':d.quarter.str.startswith('2020'),
             '2018Q4_2019Q1':d.quarter.isin(['2018-Q4','2019-Q1']),'2025Q4':d.quarter=='2025-Q4'}
    for window,mask in windows.items():
        subset=d[mask]
        for policy,g in subset.groupby('policy'):
            # Pair each candidate with the same primary dates; separately report
            # newly filled holes so availability cannot masquerade as accuracy.
            base=pivot.primary.reindex(pd.MultiIndex.from_frame(g[['quarter','ref_date']])).to_numpy()
            valid=np.isfinite(g.forecast)&np.isfinite(g.actual_first)
            for scope,take in [('available',valid),('paired_primary',valid&np.isfinite(base)),('primary_missing',valid&~np.isfinite(base))]:
                selected=g[take];e=selected.error
                per_quarter=selected.groupby('quarter').error.apply(lambda x:x.abs().mean())
                result.append({'window':window,'policy':policy,'scope':scope,'attempted':len(g),'n':len(e),
                               'quarters':selected.quarter.nunique(),'mae':e.abs().mean(),'rmse':np.sqrt((e**2).mean()),
                               'bias':e.mean(),'quarter_balanced_mae':per_quarter.mean()})
    return pd.DataFrame(result)


def screen(provider,grid,output):
    cfg=provider.config;config=ComponentConfig.from_yaml('government',cfg['components']['government'])
    start=pd.Period(cfg['meta']['train_start'],freq='Q').start_time
    outcomes={q:first_government_growth(provider,pd.Period(q.replace('-',''),freq='Q').start_time) for q in grid.quarter.unique()}
    rows=[];availability=[]
    for i,r in enumerate(grid.itertuples()):
        quarter=pd.Period(r.quarter.replace('-',''),freq='Q').start_time;ref=pd.Timestamp(r.ref_date)
        monthly,targets,_,audit=provider.snapshot(ref)
        monthly=monthly[monthly.index<quarter+pd.offsets.QuarterBegin(startingMonth=1)]
        targets=targets.copy();targets.loc[targets.index>=quarter,:]=np.nan
        known=targets.index[np.isfinite(targets.gdp_growth)]
        if not len(known):raise ValueError('No released training targets')
        panel=build_bridge_quarterly(monthly).join(targets).loc[start:]
        actual,release=outcomes[r.quarter]
        if release is None or ref>=pd.Timestamp(release):raise ValueError('Non-prerelease government row')
        for item in component_forecasts(panel,quarter,known.max(),config,cfg['meta']['exclude_quarters']):
            item.update(quarter=r.quarter,ref_date=str(ref.date()),actual_first=actual,actual_release=release,
                        train_end=str(known.max().date()),production_target_match=ref.to_period('Q')==quarter.to_period('Q'))
            rows.append(item)
        fiscal=next(a for a in audit['sources'] if a['alias']=='federal_expenditures')
        availability.append(dict(quarter=r.quarter,ref_date=str(ref.date()),**fiscal))
        if i%50==0:print(f'component {i+1}/{len(grid)}',flush=True)
    result=pd.DataFrame(rows);result.to_csv(output/'component_predictions.csv',index=False)
    component_metrics(result).to_csv(output/'component_summary.csv',index=False)
    pd.DataFrame(availability).to_csv(output/'fiscal_availability.csv',index=False)
    return result


def headline(provider,grid,output,n_boot=500):
    from gdp.backtest.kalman_validation import select_grid
    from gdp.backtest.nowcast_trajectory import run_trajectory
    from gdp.backtest.vintage_replay import score_comparison
    from gdp.data.advance_gdp import load_advance_gdp,load_advance_release_dates
    cfg=provider.config
    # Predetermined 45/14-day screen, plus all previously identified Q4 holes.
    selected=select_grid(grid)[['quarter','ref_date']]
    extra=grid[(grid.quarter=='2025-Q4')&grid.ref_date.isin(['2025-12-03','2025-12-10','2025-12-17'])][['quarter','ref_date']]
    selected=pd.concat([selected,extra]).drop_duplicates().sort_values(['quarter','ref_date'])
    selected.to_csv(output/'headline_grid.csv',index=False)
    end=pd.to_datetime(grid.ref_date).max()+pd.Timedelta(days=1)
    monthly,quarterly,_,_=provider.snapshot(end)
    start=pd.Period(cfg['meta']['train_start'],freq='Q').start_time
    panel=build_bridge_quarterly(monthly).join(quarterly).loc[start:]
    advance_path=ROOT/'results/backtest/release_scorecards/gdp_advance_refreshed.csv'
    advance=load_advance_gdp(advance_path);releases=load_advance_release_dates(advance_path)
    # Cache inference frames for exact paired inputs. Every fit remains a full
    # bridge/factor/Kalman/HF refit under the repaired source contract.
    @lru_cache(maxsize=128)
    def snapshot(ref):return provider.snapshot(ref)
    results={}
    for policy in ('primary','employment_ar_backup','lagged_fiscal_backup'):
        configs={k:ComponentConfig.from_yaml(k,v) for k,v in cfg['components'].items()}
        configs['government']=candidates(configs['government'])[policy]
        print('headline '+policy,flush=True)
        result=run_trajectory(panel,monthly,pd.DataFrame(),configs,cfg['groups'],advance,releases,
            oos_start=grid.quarter.min().replace('-Q','Q'),n_boot=n_boot,
            exclude_quarters=cfg['meta']['exclude_quarters'],kalman_config=cfg['meta']['kalman_dfm'],
            daily_config=provider.daily_config,snapshot_provider=snapshot,reference_grid=selected)
        result['ref_date']=pd.to_datetime(result.ref_date).dt.strftime('%Y-%m-%d')
        # Explicitly retain scheduled holes rather than silently shrinking scores.
        expected=grid[['quarter','ref_date','days_to_release','actual_advance']].merge(selected,on=['quarter','ref_date'],validate='one_to_one')
        result=expected.merge(result.drop(columns=['days_to_release','actual_advance']),on=['quarter','ref_date'],how='left',validate='one_to_one')
        result.to_csv(output/f'headline_{policy}.csv',index=False);results[policy]=result
    report={policy:score_comparison(results['primary'],candidate) for policy,candidate in results.items() if policy!='primary'}
    # The generic comparison's old labels are renamed for this same-vintage test.
    text=json.dumps(_json_safe(report),indent=2).replace('revised_lag_baseline','primary').replace('input_vintage','candidate')
    (output/'headline_summary.json').write_text(text)
    return report


def run(output=OUTPUT,with_headline=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    provider=GDPVintageInputs()
    if provider.errors:raise ValueError(f'Unverified required vintage caches: {provider.errors}')
    path=ROOT/'results/backtest/cadence/gdp/predictions.csv';grid=pd.read_csv(path)
    grid=grid[grid.days_to_release>0].copy()
    if grid.duplicated(['quarter','ref_date']).any():raise ValueError('Duplicate forecast dates')
    sources=[path,Path(__file__),ROOT/'src/gdp/config/gdp_components.yaml',ROOT/'src/gdp/config/daily_sources.yaml',
             ROOT/'results/backtest/release_scorecards/gdp_advance_refreshed.csv',
             *sorted(provider.cache_dir.glob('*.csv')),*sorted(provider.cache_dir.glob('*.manifest.json'))]
    sources+=list((ROOT/'src/gdp/models').glob('*.py'))+[ROOT/'src/gdp/backtest/nowcast_trajectory.py',ROOT/'src/gdp/data/vintage_inputs.py',ROOT/'src/gdp/data/transforms.py',ROOT/'src/gdp/data/source_contracts.py',ROOT/'src/gdp/nowcast/daily_engine.py']
    manifest={'schema':'government-validation/1','decision':'research_only_no_promotion',
              'source_policy':'ALFRED strict before cutoff; native quarterly fiscal changes; no approximate 120-day mask',
              'candidate_policy':'predeclared primary, employment/AR backup, lagged fiscal/employment/AR backup, AR backup and simple baselines',
              'fiscal_contract':'Lag1 backup uses exact previous-quarter fiscal growth or one additional quarter carry; no unlimited carry; federal current expenditure is not real total government consumption/investment.',
              'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              'limitations':['Developmental screen, not untouched or observed-email evidence.',
                             'Shutdown-window labels are quarter screens, not causal estimates of shutdown effects.',
                             'All candidates reuse cached series; no new monthly Treasury spending archive is available here.',
                             'Full replay uses input-change refits and residual bootstrap; no versioned daily calibration or probability validation.',
                             'Headline grid includes post-quarter dates; production current-quarter subset must be assessed separately.']}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (output/'executed_initial_source.py').write_bytes(Path(__file__).read_bytes())
    screen(provider,grid,output)
    if with_headline:headline(provider,grid,output)
    from gdp.backtest.government_report import finalize
    finalize(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--headline',action='store_true');parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();run(args.output,args.headline)
