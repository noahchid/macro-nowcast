"""Cached-vintage, out-of-sample component residuals for causal GDP HF research.

No HF adjustment is applied to baseline forecasts. Labels use the initial
archived release of each component, with both real levels selected at the same
vintage before calculating growth. Initial archive dates are not asserted to be
publisher release dates when ALFRED coverage starts late. All fallback/missing
rows are retained; learners must select primary, finite, released outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT
from gdp.data.vintage_inputs import GDPVintageInputs, LEVEL_SERIES, CONTRIBUTION_SERIES, select_vintage
from gdp.data.transforms import build_bridge_quarterly
from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.nowcast.hf_adjust import build_hf_quarterly, feature_specs

GRID = ROOT/'results/backtest/gdp_vintages/predictions.csv'
OUTPUT = ROOT/'results/backtest/gdp_hf_causal/panel.csv'


def extend_early_grid(grid):
    """Add weekly month-1/2 dates without dropping any original target/date."""
    effective = grid[['quarter', 'ref_date']].copy()
    effective['ref_date'] = pd.to_datetime(effective.ref_date).dt.normalize()
    additions = []
    for quarter in sorted({_quarter(q) for q in effective.quarter}):
        label = f'{quarter.year}-Q{quarter.quarter}'
        for offset in (7, 14, 21, 28, 35, 42, 49, 56):
            date = quarter + pd.Timedelta(days=offset)
            position = (date.year-quarter.year)*12+date.month-quarter.month+1
            if position in (1, 2):
                additions.append({'quarter': label, 'ref_date': date})
    effective['quarter'] = effective.quarter.map(lambda q: f'{_quarter(q).year}-Q{_quarter(q).quarter}')
    return (pd.concat([effective, pd.DataFrame(additions)], ignore_index=True)
            .drop_duplicates(['quarter', 'ref_date'])
            .sort_values(['quarter', 'ref_date']).reset_index(drop=True))


def _quarter(value):
    return pd.Period(str(value).replace('-Q','Q'),freq='Q').start_time


def first_component_outcomes(provider, quarters, components=None):
    components = list(components or provider.config.get('components', {}))
    rows=[]
    for quarter in sorted({_quarter(q) for q in quarters}):
        for component in components:
            column=component+'_growth'
            sid=provider.mapping['quarterly'].get(column)
            releases=provider.frames.get(sid)
            label=np.nan;date=pd.NaT;status='missing_source'
            if releases is not None:
                target=releases[(releases.date==quarter)&np.isfinite(releases.value)]
                status='missing_initial_target_release'
                if len(target):
                    date=target.realtime_start.min()
                    selected=select_vintage(releases,date+pd.Timedelta(days=1))
                    values=selected.value.resample('QS').last()
                    if column in LEVEL_SERIES:
                        previous=(quarter.to_period('Q')-1).start_time
                        before=values.get(previous,np.nan);current=values.get(quarter,np.nan)
                        if np.isfinite(before) and before>0 and np.isfinite(current) and current>0:
                            label=float(((current/before)**4-1)*100)
                            status='initial_archived_release_same_vintage_levels'
                        else:
                            status='missing_prior_level_at_initial_release'
                    elif column in CONTRIBUTION_SERIES:
                        label=float(values.get(quarter,np.nan))
                        status='initial_archived_release_direct_contribution'
                    else:
                        status='unrecognized_component_units'
            rows.append({'target_quarter':quarter,'component':component,'label_release_date':date,
                         'actual_first':label,'label_status':status,'label_series_id':sid,
                         'label_units':'annual_pp_contribution' if column in CONTRIBUTION_SERIES else 'qoq_saar_percent',
                         'label_vintage_lag_days':int((date-(quarter+pd.offsets.QuarterEnd())).days) if pd.notna(date) else None})
    return pd.DataFrame(rows)


def build_panel(grid, provider, config=None, daily_config=None):
    config=provider.config if config is None else config
    daily_config=provider.daily_config if daily_config is None else daily_config
    configs={k:ComponentConfig.from_yaml(k,c) for k,c in config['components'].items()}
    dates=grid[['quarter','ref_date']].copy()
    dates['target_quarter']=dates.quarter.map(_quarter)
    dates['ref_date']=pd.to_datetime(dates.ref_date).dt.normalize()
    if dates.duplicated(['target_quarter','ref_date']).any():
        raise ValueError('Duplicate target-quarter/reference-date grid rows')
    if dates[['target_quarter','ref_date']].isna().any().any():
        raise ValueError('Missing forecast grid dates')
    if (dates.ref_date<dates.target_quarter).any():
        raise ValueError('Forecast dates must be within or after the target quarter')
    labels=first_component_outcomes(provider,dates.quarter,configs).set_index(['target_quarter','component'])
    start=pd.Period(config.get('meta',{}).get('train_start','2005-Q1'),freq='Q').start_time
    excluded=config.get('meta',{}).get('exclude_quarters',[])
    features=list(feature_specs(daily_config))
    rows=[]
    for position,record in enumerate(dates.itertuples(index=False)):
        quarter,cutoff=record.target_quarter,record.ref_date
        monthly,quarterly,daily,audit=provider.snapshot(cutoff)
        end=quarter+pd.offsets.QuarterEnd()
        monthly=monthly.loc[(monthly.index>=start)&(monthly.index<=end)]
        quarterly=quarterly.loc[quarterly.index>=start].copy()
        targets=quarterly[[c for c in quarterly if c.endswith('_growth')]].copy()
        targets.loc[targets.index>=quarter,:]=np.nan
        known=targets.index[(targets.index<quarter)&np.isfinite(targets.gdp_growth)]
        train_end=known.max() if len(known) else pd.NaT
        bridge=build_bridge_quarterly(monthly).join(targets,how='outer')
        bridge=bridge.loc[:quarter]
        # Future-reference market observations never enter this quarter's HF mean.
        hf=build_hf_quarterly(daily.loc[daily.index<=end],daily_config)
        hf_values={f'hf__{name}':float(hf.loc[quarter,name]) if quarter in hf.index and name in hf else np.nan for name in features}
        month_position=(cutoff.year-quarter.year)*12+cutoff.month-quarter.month+1
        for component,cfg in configs.items():
            baseline=np.nan;kind='missing';fit_ok=False;error=None
            model=BridgeModel(cfg,exclude_quarters=excluded)
            try:
                if pd.notna(train_end):
                    fit_ok=bool(model.fit(bridge,train_end=str(train_end.date())))
                if fit_ok:
                    baseline=float(model.forecast_one(bridge,quarter))
                    kind=('release_fallback' if model.last_release_fallback else
                          'ar' if model._using_fallback else 'primary')
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc)
            label=labels.loc[(quarter,component)].to_dict()
            status='emitted' if np.isfinite(baseline) else 'missing_baseline'
            row={'forecast_date':cutoff,'target_quarter':quarter,'component':component,
                 'baseline':baseline,'baseline_kind':kind,'baseline_status':status,
                 'horizon':min(month_position,4),'calendar_month_position':month_position,
                 'training_last_released_quarter':train_end,
                 'fit_diagnostics':json.dumps({'fit_ok':fit_ok,'fit_error':error,
                     'features':getattr(model,'feature_cols',[]),
                     'residual_observations':len(getattr(model,'residuals',[])),
                     'input_audit':getattr(model,'last_feature_audit',[])},default=str),
                 'input_provenance':audit.get('provenance','unknown'),
                 **label,**hf_values}
            row['residual']=row['actual_first']-baseline
            row['pre_release']=bool(pd.notna(row['label_release_date']) and cutoff<row['label_release_date'])
            rows.append(row)
        if position%50==0:
            print(f'Built {position+1}/{len(dates)} forecast dates',flush=True)
    return pd.DataFrame(rows)


def run(grid_path=GRID, output=OUTPUT, *, extend_early=False):
    grid_path,output=Path(grid_path),Path(output)
    provider=GDPVintageInputs()
    inputs=[grid_path,ROOT/'src/gdp/config/gdp_components.yaml',ROOT/'src/gdp/config/daily_sources.yaml',
            *sorted(provider.cache_dir.glob('*.csv')),*sorted(provider.cache_dir.glob('*.manifest.json'))]
    sources=[Path(__file__),ROOT/'src/gdp/models/bridge_model.py',ROOT/'src/gdp/data/vintage_inputs.py',
             ROOT/'src/gdp/data/transforms.py',ROOT/'src/gdp/data/fred_fetcher.py',
             ROOT/'src/gdp/data/source_contracts.py',ROOT/'src/gdp/nowcast/hf_adjust.py']
    def hashes():return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+sources}
    frozen=hashes()
    grid=pd.read_csv(grid_path)
    effective_grid=extend_early_grid(grid) if extend_early else grid[['quarter','ref_date']].copy()
    print(f'Effective grid: {len(effective_grid)} dates ({len(grid)} original; early extension={extend_early})',flush=True)
    panel=build_panel(effective_grid,provider)
    if frozen!=hashes():raise RuntimeError('GDP HF panel source/input changed during build')
    output.parent.mkdir(parents=True,exist_ok=True)
    effective_grid_path=output.with_name(output.stem+'.grid.csv')
    effective_grid.to_csv(effective_grid_path,index=False)
    panel.to_csv(output,index=False)
    manifest={'purpose':'Causal OOS GDP component HF residual training panel; no HF baseline adjustment.',
              'input_code_sha256':frozen,'panel_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
              'original_grid_dates':len(grid),'grid_dates':len(effective_grid),'rows':len(panel),'components':sorted(panel.component.unique()),
              'effective_grid_path':str(effective_grid_path.relative_to(ROOT)),
              'effective_grid_sha256':hashlib.sha256(effective_grid_path.read_bytes()).hexdigest(),
              'generated_grid_policy':'original_dates_plus_Qstart_offsets_7_14_21_28_35_42_49_56_in_months1_2' if extend_early else 'original_grid',
              'baseline_kind_counts':panel.baseline_kind.value_counts().to_dict(),
              'finite_baselines':int(np.isfinite(panel.baseline).sum()),
              'finite_labels':int(np.isfinite(panel.actual_first).sum()),
              'primary_prerelease_rows':int(((panel.baseline_kind=='primary')&panel.pre_release&np.isfinite(panel.baseline)&np.isfinite(panel.actual_first)).sum()),
              'source_coverage':provider.coverage(),
              'limitations':['Initial archived component releases, not an independent BEA publication archive.',
                             'Reused development grid and current model specification; no independent holdout.',
                             'Missing and fallback rows retained; primary-only learner must also gate outcome availability.']}
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['input_code_sha256','source_coverage']},indent=2),flush=True)
    return panel


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid',type=Path,default=GRID)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--extend-early-grid',action='store_true')
    args=parser.parse_args();run(args.grid,args.output,extend_early=args.extend_early_grid)
