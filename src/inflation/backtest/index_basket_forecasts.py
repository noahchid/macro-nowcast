"""Paired monthly research replay for #42. Not a production-cadence promotion gate."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from inflation.backtest.basket_validation import metrics
from inflation.backtest.index_basket_validation import OUTPUT, CANDIDATE, catalog, reconstruct, select_release, positive
from inflation.backtest.walk_forward import run_backtest
from inflation.forecast.forecaster import Forecaster
from inflation.models.aggregator import Aggregator
from inflation.models.model_registry import build_item_configs, build_models, fit_all, load_config
from inflation.nowcast.probability import DEFAULT_THRESHOLDS
from shared.paths import ROOT


def aggregate_forecast(points, date, origin, asof, levels, history, releases, config, target):
    """Convert item YoY forecasts to levels and project the last published index.

    The actual aggregate is anchored at origin (never a future target). Samples
    use exactly the same map as points. Weight changes unavailable at asof are
    not assumed. This has no fitted reconciliation constant.
    """
    date, origin = pd.Timestamp(date), pd.Timestamp(origin)
    if date <= origin:
        raise ValueError('Forecast target must follow origin')
    release = select_release(releases, date, asof)
    base = pd.Timestamp(release['base'])
    if base > origin:
        raise ValueError('Weight reference index is not observed at origin')
    weights = release['weights'].copy()
    for node, spec in config['partitions'].items():
        if 'residual' in spec:
            weights[spec['residual']] = weights[node] - sum(weights[k] for k in spec['children'] if k != spec['residual'])
    items = build_item_configs(config)
    keys = [k for k,v in items.items() if target == 'headline' or v.group not in {'food','energy'}]
    yearago = date - pd.DateOffset(years=1)
    if yearago > origin:
        raise ValueError('Forecast horizon requires an unobserved year-ago index')
    future_mass, origin_mass = 0., 0.
    for key in keys:
        base_level = history.loc[base, key+'_index']
        prior_level = history.loc[yearago, key+'_index']
        origin_level = history.loc[origin, key+'_index']
        positive([weights[key], base_level, prior_level, origin_level])
        prediction = np.asarray(points[key], dtype=float)
        positive(1+prediction/100)
        future_mass += weights[key] * prior_level/base_level * (1+prediction/100)
        origin_mass += weights[key] * origin_level/base_level
    actual_origin, actual_yearago = levels.loc[origin,target], levels.loc[yearago,target]
    positive([actual_origin, actual_yearago])
    return 100*(actual_origin/actual_yearago * future_mass/origin_mass-1)


def aligned_macro(levels, receipt):
    macro = pd.read_csv(ROOT/'data/processed/inflation_monthly.csv', index_col='date', parse_dates=True)
    by_id = {s['series_id']:s['column'] for s in receipt['series'] if s['mode'] == 'sa'}
    for config in [load_config(),load_config(CANDIDATE)]:
        for item in build_item_configs(config).values():
            if item.fred_id != 'residual':
                values = levels[by_id[item.fred_id]]
                macro[item.target_col] = values.pct_change(12,fill_method=None)*100
                macro[item.target_col.removesuffix('_yoy')] = values
    for col, key in {'cpi':'headline','core_cpi':'core','cpi_core_goods':'goods',
                     'cpi_core_services':'services','cpi_shelter':'shelter','cpi_transport_svc':'transport'}.items():
        macro[col] = levels[key]
        macro[col+'_yoy'] = levels[key].pct_change(12,fill_method=None)*100
    # Legacy residuals must be recomputed from the aligned CPI sources.
    residual_cols = {v.target_col for v in build_item_configs(load_config()).values() if v.fred_id == 'residual'}
    macro = macro.drop(columns=list(residual_cols), errors='ignore')
    return macro.loc['2012-12-01':]


def run():
    receipt = json.loads((OUTPUT/'levels_manifest.json').read_text())
    path = OUTPUT/'sa_levels.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['files'][path.name]:
        raise ValueError('CPI input checksum mismatch')
    levels = pd.read_csv(path,index_col='date',parse_dates=True).asfreq('MS')
    config, releases = load_config(CANDIDATE), catalog()
    history = reconstruct(levels,releases,config,pd.Timestamp(receipt['retrieval_finished_at']))
    macro = aligned_macro(levels,receipt)
    # All three arms share the shorter cached macro predictor window.
    end = macro.index.max()-pd.DateOffset(months=1)
    results = {}
    for name, c in [('legacy_17',load_config()),('fixed_16',config)]:
        results[name] = run_backtest(macro,c,start='2019-01-01',end=str(end.date()),n_boot=1000)
    training = macro.copy()
    for key,item in build_item_configs(config).items():
        training[item.target_col] = history[key]
    rows, skipped = [], []
    for origin in pd.date_range('2019-01-01',end,freq='MS'):
        # Explicitly a monthly observation-cutoff experiment. Following month end
        # is a conservative timestamp for January weights, NOT a daily replay.
        asof = (origin+pd.offsets.MonthEnd(2)).tz_localize('America/New_York') + pd.Timedelta(hours=23)
        train = training.loc[:origin].copy()
        known = history.loc[:origin,'weight_available_at'].map(pd.Timestamp)
        if (known > asof).any():
            raise ValueError('Training history uses unpublished weights')
        models = fit_all(build_models(config),train,str(origin.date()))
        forecaster = Forecaster(models,Aggregator(build_item_configs(config),config['groups']))
        fc = forecaster.forecast(train,horizon=3)
        rng = np.random.default_rng(42)
        for h,(date,row) in enumerate(fc.iterrows(),1):
            if date > macro.index.max():
                continue
            points = {k:row[k+'_fc'] for k in models}
            samples = {k:m.bootstrap_samples(points[k],n_boot=1000,rng=rng) for k,m in models.items()}
            result = dict(train_end=origin,forecast_date=date,horizon=h,basket_version='cpi_dated_index_research_v1',asof=asof.isoformat())
            try:
                for target in ['headline','core']:
                    actual = macro.loc[date,'cpi_yoy' if target == 'headline' else 'core_cpi_yoy']
                    if not np.isfinite(actual):
                        raise ValueError('Missing target actual')
                    pred = aggregate_forecast(points,date,origin,asof,levels,history,releases,config,target)
                    draws = aggregate_forecast(samples,date,origin,asof,levels,history,releases,config,target)
                    lo,hi = np.quantile(draws,[.05,.95])
                    result.update({f'predicted_{target}':float(pred),f'actual_{target}':actual,
                                   f'{target}_lower':lo,f'{target}_upper':hi})
                sigma = (result['headline_upper']-result['headline_lower'])/(2*norm.ppf(.95))
                result['avg_brier'] = np.mean([(norm.sf(t,loc=result['predicted_headline'],scale=sigma)-(result['actual_headline']>t))**2 for t in DEFAULT_THRESHOLDS]) if sigma > 0 else np.nan
            except (ValueError,KeyError) as exc:
                skipped.append(dict(train_end=str(origin.date()),forecast_date=str(date.date()),reason=str(exc)))
                continue
            rows.append(result)
    results['dated_index_16'] = pd.DataFrame(rows)
    keys = ['train_end','forecast_date','horizon']
    common = results['dated_index_16'][keys]
    for frame in results.values():
        common = common.merge(frame[keys],on=keys,validate='one_to_one')
    summaries = []
    for name,frame in results.items():
        frame.to_csv(OUTPUT/f'{name}_forecasts_all.csv',index=False)
        paired = common.merge(frame,on=keys,validate='one_to_one')
        paired.to_csv(OUTPUT/f'{name}_forecasts_paired.csv',index=False)
        scores = metrics(paired,forecast=True)
        for score in scores:
            mask = paired.horizon.eq(score['horizon'])
            if score['window'] == 'since2023': mask &= paired.forecast_date >= '2023-01-01'
            if score['window'] == 'shock2020_2021': mask &= paired.forecast_date.between('2020-01-01','2021-12-31')
            score.update(policy=name,headline_avg_brier=paired.loc[mask,'avg_brier'].mean())
        summaries.extend(scores)
    pd.DataFrame(summaries).to_csv(OUTPUT/'forecast_summary.csv',index=False)
    files = [path,OUTPUT/'levels_manifest.json',OUTPUT/'weight_catalog.json',ROOT/'data/processed/inflation_monthly.csv',
             *sorted((ROOT/'src/inflation').rglob('*.py')),*sorted((ROOT/'src/inflation/config').glob('*.yaml')),
             ROOT/'src/shared/ridge_fit.py']
    report = dict(research_only=True,production_promoted=False,paired_rows=len(common),skipped=skipped,
                  counts={name:len(frame) for name,frame in results.items()},summary=summaries,
                  limitations=['Expanding monthly fits, revised observations and lagged cached macro predictors; not daily production cadence.',
                               'Monthly asof is following-month end; not an actual release-vintage availability replay.',
                               'Legacy independent item bootstrap is retained for comparability; intervals are uncalibrated.',
                               'Forecasts anchor to the last observed published aggregate; no future residual reconciliation.',
                               'Production artifacts, reports, Fed signals and calibration stores are unchanged.'],
                  hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUTPUT/'forecast_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(pd.DataFrame(summaries).query("window == 'since2023'").to_string(index=False))


if __name__ == '__main__':
    run()
