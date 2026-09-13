"""Bounded government bridge fallback comparison on cached ALFRED vintages.

Both variants use the current native-frequency/source contracts and allowed
one-quarter carry. Only the released-input backup differs. No network or
production writes; this is not a refit of the complete headline ensemble.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gdp.data.vintage_inputs import GDPVintageInputs,select_vintage
from gdp.data.transforms import build_bridge_quarterly
from gdp.models.bridge_model import ComponentConfig,BridgeModel
from shared.paths import ROOT
from shared.signal import _json_safe


def compare_panel(panel, quarter, train_end, config, actual=np.nan):
    """Fit paired government bridges on identical released training observations."""
    configs={'primary_only':replace(config,release_fallback_predictors=[]),'release_fallback':config}
    rows=[]
    for name,cfg in configs.items():
        model=BridgeModel(cfg)
        fitted=model.fit(panel,train_end=str(train_end))
        forecast=model.forecast_one(panel,quarter) if fitted else np.nan
        rows.append({'model':name,'forecast':forecast,'actual_first':actual,
                     'error':forecast-actual,'fit_ok':fitted,'release_fallback_used':model.last_release_fallback,
                     'ar_only_fit':model._using_fallback,'training_rows':len(model.residuals),
                     'backup_training_rows':len(model.release_fallback_model.residuals) if model.release_fallback_model is not None else 0,
                     'feature_audit':json.dumps(_json_safe(getattr(model,'last_feature_audit',[])))})
    return rows


def first_government_growth(provider,quarter):
    """Both real government levels from the first target-quarter release vintage."""
    frame=provider.frames.get('GCEC1')
    if frame is None:return np.nan,None
    first=frame[(frame.date==quarter)&np.isfinite(frame.value)]
    if first.empty:return np.nan,None
    release=first.realtime_start.min()
    known=select_vintage(frame,release+pd.Timedelta(days=1)).value
    previous=quarter-pd.offsets.QuarterBegin(startingMonth=1)
    if quarter not in known or previous not in known:return np.nan,str(release.date())
    return float(((known.loc[quarter]/known.loc[previous])**4-1)*100),str(release.date())


def run(output=ROOT/'results/backtests/gdp_source_contracts',quarter='2025-Q4'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    provider=GDPVintageInputs()
    cfg=ComponentConfig.from_yaml('government',provider.config['components']['government'])
    # Research candidate only: do not require or promote a production fallback.
    cfg=replace(cfg,release_fallback_predictors=[
        {'name':'gov_employment','fred_id':'USGOVT','transform':'mom','lag':0},
        {'name':'_ar1','lag':1}])
    quarter=pd.Period(quarter,freq='Q').start_time
    old=pd.read_csv(ROOT/'results/backtest/gdp_vintages/predictions.csv')
    old=old[old.quarter==str(quarter.to_period('Q')).replace('Q','-Q')]
    dates=pd.to_datetime(old.ref_date)
    actual,actual_release=first_government_growth(provider,quarter)
    rows=[]
    for cutoff in dates:
        monthly,targets,_,audit=provider.snapshot(cutoff)
        if 'federal_expenditures_qoq' not in monthly:
            raise ValueError('Native quarterly fiscal transform unavailable; wait for source contract implementation')
        monthly=monthly[monthly.index<quarter+pd.offsets.QuarterBegin(startingMonth=1)]
        targets=targets.copy();targets.loc[targets.index>=quarter,:]=np.nan
        known=targets.index[np.isfinite(targets.gdp_growth)]
        if not len(known):continue
        start=pd.Period(provider.config.get('meta',{}).get('train_start','2005-Q1'),freq='Q').start_time
        panel=build_bridge_quarterly(monthly).join(targets).loc[start:]
        for row in compare_panel(panel,quarter,known.max(),cfg,actual):
            row.update(quarter=str(quarter.date()),forecast_date=str(cutoff.date()),train_end=str(known.max().date()),actual_release=actual_release,
                       source_policy='ALFRED release strictly before cutoff; native quarterly fiscal qoq; at most one-quarter carry')
            rows.append(row)
    result=pd.DataFrame(rows);result.to_csv(output/'government_comparison.csv',index=False)
    paths=[ROOT/'src/gdp/config/gdp_components.yaml',Path(__file__),ROOT/'src/gdp/data/fred_fetcher.py',ROOT/'src/gdp/data/source_contracts.py',ROOT/'src/gdp/models/bridge_model.py',ROOT/'src/gdp/data/vintage_inputs.py',ROOT/'src/gdp/data/transforms.py']
    paths+=list(provider.cache_dir.glob('*.csv'))
    hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    summary={'quarter':str(quarter.date()),'first_government_growth':actual,'actual_release':actual_release,
             'outcome_provenance':{'series':'GCEC1','transform':'QoQ SAAR using current and previous quarter real levels at first target release','cache_sha256':hashlib.sha256((provider.cache_dir/'GCEC1.csv').read_bytes()).hexdigest()},
             'candidate_policy':'research_only; not promoted to production configuration',
             'coverage':result.groupby('model').forecast.agg(['size','count']).reset_index().to_dict('records'),
             'new_fallback_rows':result[result.release_fallback_used].to_dict('records'),
             'hashes':hashes,'limitations':['Government component only; no headline/factor/Kalman/HF model refit.','Primary and backup use new quarterly qoq contract; old saved forecast numbers are not a controlled comparator.','First-release government outcome reconstructed from GCEC1 levels at that release.','ALFRED date-only snapshots exclude same-day data.']}
    (output/'report.json').write_text(json.dumps(_json_safe(summary),indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/backtests/gdp_source_contracts');p.add_argument('--quarter',default='2025-Q4');a=p.parse_args();run(a.output,a.quarter)
