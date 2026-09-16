"""Offline current-contract Kalman screen on dated GDP vintages; no promotion."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from shared.paths import ROOT
from shared.signal import _json_safe
from gdp.data.vintage_inputs import GDPVintageInputs
from gdp.backtest.cadence import ScheduledGDPFits
from gdp.models.kalman_dfm import KalmanDFM

POLICIES = ['default', 'one_factor', 'last_gdp', 'mean4', 'default_mean4_25']


def select_grid(frame):
    """Two predetermined nearest horizons per target, without consulting errors."""
    frame = frame[frame.days_to_release > 0].copy()
    if frame.duplicated(['quarter', 'ref_date']).any():
        raise ValueError('Duplicate GDP grid keys')
    rows = []
    for quarter, group in frame.groupby('quarter'):
        for horizon in (45, 14):
            chosen = group.assign(distance=abs(group.days_to_release-horizon)).sort_values(['distance', 'ref_date']).iloc[0]
            row = chosen.to_dict(); row['screen_horizon'] = horizon
            rows.append(row)
    return pd.DataFrame(rows).sort_values(['ref_date', 'quarter']).reset_index(drop=True)


def gdp_baselines(targets, target):
    series = targets.loc[targets.index < target, 'gdp_growth'].sort_index().asfreq('QS')
    last = series.iloc[-1] if len(series) else np.nan
    recent = series.tail(4)
    mean = recent.mean() if len(recent) == 4 and np.isfinite(recent).all() else np.nan
    return float(last), float(mean)


def calibrate(panel, window=12, minimum=8):
    """Signed residual bands, unique prior quarters and strictly released outcomes."""
    rows = []
    for current in panel.itertuples():
        history = panel[(panel.quarter < current.quarter) & (panel.release_date < current.ref_date)
                        & (panel.ref_date < current.ref_date) & (panel.screen_horizon == current.screen_horizon)]
        history = history.sort_values('ref_date').drop_duplicates('quarter', keep='last')
        for policy in POLICIES:
            available = history[np.isfinite(history[[policy, 'actual_advance']]).all(axis=1)].tail(window)
            error = available.actual_advance-available[policy]
            point = getattr(current, policy)
            if len(error) >= minimum and np.isfinite(point):
                lower, upper = point+np.quantile(error, [.05, .95])
            else:
                lower = upper = np.nan
            rows.append(dict(quarter=current.quarter, ref_date=current.ref_date,
                             screen_horizon=current.screen_horizon, policy=policy, point=point,
                             actual=current.actual_advance, lower=lower, upper=upper,
                             n_history=len(error), latest_outcome=available.release_date.max()))
    return pd.DataFrame(rows)


def metrics(panel, intervals):
    rows = []
    for name, mask in [('all', panel.days_to_release>0), ('excluding_shock', ~panel.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])),
                       ('since2023', panel.quarter>='2023-Q1'), ('since2025', panel.quarter>='2025-Q1'),
                       ('shock', panel.quarter.isin(['2020-Q1','2020-Q2','2020-Q3']))]:
        for horizon in (45,14):
            selected = panel[mask & (panel.screen_horizon==horizon)]
            common = selected[np.isfinite(selected[POLICIES+['actual_advance']]).all(axis=1)]
            band = intervals[(intervals.quarter.isin(common.quarter)) & (intervals.screen_horizon==horizon)].copy()
            finite = np.isfinite(band[['lower','upper','actual']]).all(axis=1)
            band['common'] = finite.groupby(band.quarter).transform('all')
            band = band[band.common]
            for policy in POLICIES:
                error = common[policy]-common.actual_advance
                b = band[band.policy==policy]
                width = b.upper-b.lower
                score = width+20*(b.lower-b.actual).clip(lower=0)+20*(b.actual-b.upper).clip(lower=0)
                point_metrics = dict(window=name,horizon=horizon,policy=policy,attempted=len(selected),n=len(common),
                                     mae=error.abs().mean(),rmse=np.sqrt((error**2).mean()),bias=error.mean())
                rows.append(dict(point_metrics,interval_method='released_residual12',
                                 interval_n=len(b),coverage=b.actual.between(b.lower,b.upper).mean(),
                                 width=width.mean(),interval_score=score.mean()))
                if policy in ('default', 'one_factor'):
                    analytic = common[common.quarter.isin(b.quarter)]
                    lo,hi = analytic[policy+'_lower'],analytic[policy+'_upper']
                    actual = analytic.actual_advance
                    valid = np.isfinite(lo)&np.isfinite(hi)&(lo<=hi)
                    width = hi[valid]-lo[valid]
                    score = width+20*(lo[valid]-actual[valid]).clip(lower=0)+20*(actual[valid]-hi[valid]).clip(lower=0)
                    rows.append(dict(point_metrics,interval_method='analytical90',interval_n=int(valid.sum()),
                                     coverage=actual[valid].between(lo[valid],hi[valid]).mean(),
                                     width=width.mean(),interval_score=score.mean()))
    return pd.DataFrame(rows)


def run(output, max_quarters=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    config_path=ROOT/'src/gdp/config/gdp_components.yaml'
    daily_path=ROOT/'src/gdp/config/daily_sources.yaml'
    grid_path=ROOT/'results/backtest/cadence/gdp/predictions.csv'
    cache=ROOT/'results/backtest/gdp_vintages/input_cache'
    cfg=yaml.safe_load(config_path.read_text());daily=yaml.safe_load(daily_path.read_text())
    grid=select_grid(pd.read_csv(grid_path))
    if max_quarters: grid=grid[grid.quarter.isin(sorted(grid.quarter.unique())[:max_quarters])]
    sources=[config_path,daily_path,grid_path,Path(__file__),ROOT/'src/gdp/data/vintage_inputs.py',
             ROOT/'src/gdp/backtest/cadence.py',ROOT/'src/gdp/training.py',ROOT/'src/gdp/quarterly_update.py',
             ROOT/'src/gdp/data/transforms.py',ROOT/'src/gdp/data/fred_fetcher.py',ROOT/'src/gdp/models/kalman_dfm.py',
             *sorted(cache.glob('*.csv')),*sorted(cache.glob('*.manifest.json'))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    provider=GDPVintageInputs(config=cfg,daily_config=daily,cache_dir=cache)
    scheduler=ScheduledGDPFits(provider,cfg)
    fitted={};records=[]
    for row in grid.itertuples():
        ref=pd.Timestamp(row.ref_date);target=pd.Period(row.quarter.replace('-',''),freq='Q').start_time
        monthly,quarterly,_,audit=provider.snapshot(ref)
        fit_monthly,fit_targets,_,receipt=scheduler.snapshot_for(ref,target)
        item=dict(quarter=row.quarter,ref_date=ref,screen_horizon=row.screen_horizon,
                  days_to_release=row.days_to_release,release_date=ref+pd.Timedelta(days=row.days_to_release),
                  actual_advance=row.actual_advance,fit_date=receipt['fit_date'],fit_key=receipt['fit_key'])
        item['last_gdp'],item['mean4']=gdp_baselines(quarterly,target)
        for policy,factors,orders in [('default',cfg['meta']['kalman_dfm']['n_factors'],cfg['meta']['kalman_dfm']['factor_orders']),('one_factor',1,1)]:
            key=(receipt['fit_key'],policy)
            if key not in fitted:
                np.random.seed(42)
                model=KalmanDFM(n_factors=factors,factor_orders=orders,
                                indicator_cols=cfg['meta']['kalman_dfm']['indicators'],
                                exclude_quarters=cfg['meta']['exclude_quarters'])
                model.fit(fit_monthly,fit_targets.gdp_growth)
                fitted[key]=model
            model=fitted[key]
            point,lower,upper=model.nowcast_with_ci(monthly_panel=monthly,target_quarter=target)
            item[policy]=point;item[policy+'_lower']=lower;item[policy+'_upper']=upper
            item[policy+'_diagnostics']=json.dumps(_json_safe({'fit':model.fit_diagnostics,'predict':model.prediction_diagnostics}),sort_keys=True)
        item['default_mean4_25']=.75*item['default']+.25*item['mean4']
        records.append(item)
        print(f"{row.quarter} h{row.screen_horizon}: default={item['default']:.3f} one={item['one_factor']:.3f} actual={item['actual_advance']:.3f}",flush=True)
        pd.DataFrame(records).to_csv(output/'predictions.csv',index=False)
    panel=pd.DataFrame(records);bands=calibrate(panel);summary=metrics(panel,bands)
    bands.to_csv(output/'intervals.csv',index=False);summary.to_csv(output/'summary.csv',index=False)
    if hashes!={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}:
        raise ValueError('Inputs changed during Kalman evaluation')
    report={'hashes':hashes,'rows':len(panel),'quarters':panel.quarter.nunique(),'fit_count':len(fitted),
            'coverage':provider.coverage(),'fit_receipts':scheduler.receipts,'metrics':summary.to_dict('records'),
            'limitations':['Development screen, no production changes or holdout claims.',
            'Current source contracts and scheduled target-gated fitting on cached ALFRED vintages; strict prior-date release approximation.',
            'Two nearest prerelease grid horizons per quarter; not full daily/current-target emission coverage.',
            'GDP first-release labels inherited from prior replay, not newly audited publisher releases.',
            'Kalman-only comparison; saved older bridge/factor points are not mixed into a current headline ensemble.',
            'Signed residual bands use at most12 earlier released quarters and minimum8; no conditional coverage guarantee.',
            'Analytical model intervals omit parameter/revision uncertainty; neither band is a reconstruction of emailed pooled OOS intervals.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/backtest/gdp_kalman_validation')
    parser.add_argument('--max-quarters',type=int)
    args=parser.parse_args();print(run(args.output,args.max_quarters).to_string(index=False))
