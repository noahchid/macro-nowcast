"""Isolated #39 before/after replay. Run once per code root; no production writes.

--code-root supplies an archived prior revision's src for a paired control.
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import pandas as pd


def run(root, output, code_root, label):
    sys.path.insert(0,str(code_root/'src'))
    from inflation.backtest.walk_forward import run_backtest
    from inflation.models.model_registry import load_config
    from inflation.nowcast.daily_engine import DailyNowcastEngine
    from inflation.data.daily_fetcher import load_daily_config
    macro_path = root/'data/processed/inflation_monthly.csv'
    macro = pd.read_csv(macro_path,index_col='date',parse_dates=True)
    config = load_config(root/'src/inflation/config/cpi_items.yaml')
    output.mkdir(parents=True,exist_ok=True)
    forecast = run_backtest(macro,config,n_boot=1000)
    forecast.to_csv(output/f'{label}_forecasts.csv',index=False)
    rows = []
    for window,start in [('all','2019-01-01'),('since2023','2023-01-01')]:
        for horizon in [1,2,3]:
            selected = forecast[(forecast.forecast_date>=start)&(forecast.horizon==horizon)]
            for target in ['headline','core']:
                error = selected['predicted_'+target]-selected['actual_'+target]
                rows.append(dict(window=window,horizon=horizon,target=target,n=len(selected),mae=error.abs().mean(),bias=error.mean()))
    pd.DataFrame(rows).to_csv(output/f'{label}_summary.csv',index=False)
    bundle = pickle.loads((root/'data/processed/inflation_models.pkl').read_bytes())
    models = bundle.get('models',bundle)
    daily = pd.read_parquet(root/'data/processed/inflation_daily_hf.parquet')
    monthly = pd.read_csv(root/'data/processed/latest_forecast.csv',index_col='date',parse_dates=True)
    engine = DailyNowcastEngine(models['items'],models['aggregator'],config,load_daily_config())
    snapshots = []
    for date in ['2026-06-09 07:00','2026-06-10 08:29','2026-06-10 08:30','2026-06-11 07:00']:
        result = engine.compute_nowcast(macro,daily,monthly,pd.Timestamp(date),compute_intervals=False)
        snapshots.append(dict(asof=date,target=str(result.target_month),headline=result.headline,core=result.core,
                              horizon=result.horizon,items=result.item_nowcasts,
                              provenance=getattr(result,'feature_provenance',{})))
    inputs = [macro_path,root/'data/processed/inflation_models.pkl',root/'data/processed/inflation_daily_hf.parquet',
              root/'data/processed/latest_forecast.csv',root/'src/inflation/config/cpi_items.yaml']
    report = dict(label=label,summary=rows,daily_snapshots=snapshots,
                  limitations=['Cached revised data; not real-time release vintages or a live calibrated probability evaluation.',
                               'Monthly expanding refits and a saved June model bundle; no production files changed.',
                               'Old daily code keeps time-of-day in its target key; control timestamps normalize to midnight for an additional comparison.'],
                  inputs={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  code={str(p.relative_to(code_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((code_root/'src/inflation').rglob('*.py'))})
    # The prior engine's time-bearing target prevents exact saved-forecast lookup.
    # Save its actual daily invocation convention too, without that confounder.
    if label == 'before':
        report['daily_date_only_snapshots'] = []
        for date in ['2026-06-09','2026-06-10','2026-06-11']:
            r = engine.compute_nowcast(macro,daily,monthly,pd.Timestamp(date),compute_intervals=False)
            report['daily_date_only_snapshots'].append(dict(asof=date,headline=r.headline,core=r.core,items=r.item_nowcasts))
    (output/f'{label}_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--code-root',type=Path,required=True)
    parser.add_argument('--label',choices=['before','after'],required=True)
    args=parser.parse_args()
    run(args.root,args.root/'results/backtest/inflation_calendar_v1',args.code_root,args.label)
