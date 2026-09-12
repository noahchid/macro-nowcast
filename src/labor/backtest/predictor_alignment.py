"""Paired monthly feature-alignment diagnostic against the item-1 commit.

Uses cached revised data and known prior-month rows, not release vintages or
partial-month replay. Baseline code is loaded from an immutable git revision.
"""
from __future__ import annotations
import contextlib
import io
import json
import subprocess
import types
import pandas as pd
from labor.models.bridge_model import BridgeModel
from labor.models.ensemble_model import EnsembleNFPModel
from labor.models.model_registry import build_target_configs
from labor.backtest.training_policy import metrics
from shared.paths import ROOT, BACKTEST_DIR

BASELINE = '0ae780d'


def run():
    folder = BACKTEST_DIR/'labor_training_policy'/'inputs'
    monthly = pd.read_csv(folder/'labor_monthly.csv', index_col=0, parse_dates=True)
    weekly = pd.read_parquet(folder/'weekly_hf.parquet')
    for c in ('icsa', 'ccsa'):
        monthly[f'{c}_monthly_avg'] = weekly[c].resample('MS').mean()
    old_source = subprocess.run(['git','show',f'{BASELINE}:src/labor/models/bridge_model.py'],
                                cwd=ROOT, check=True, capture_output=True, text=True).stdout
    legacy = types.ModuleType('legacy_labor_bridge')
    exec(compile(old_source, f'{BASELINE}/bridge_model.py', 'exec'), legacy.__dict__)
    configs = build_target_configs()
    rows = []
    for key in ('unemployment', 'nfp'):
        for day in monthly[key].dropna().loc['2023-01-01':].index:
            known = monthly.loc[monthly.index < day]
            for label, bridge in [('item1', legacy.BridgeModel), ('aligned', BridgeModel)]:
                if key == 'nfp':
                    model = EnsembleNFPModel(configs[key])
                    model.ols_model = bridge(model._ols_config, exclude_covid=True)
                    model.ridge_model = bridge(model._ridge_config, exclude_covid=True, estimator='ridge')
                else:
                    model = bridge(configs[key])
                with contextlib.redirect_stdout(io.StringIO()):
                    ok = model.fit(known, str(known.index.max().date()))
                forecast = model.forecast_one(known, day) if ok else float('nan')
                rows.append(dict(target=key, date=day.date().isoformat(), model=label,
                                 forecast=forecast, actual=float(monthly.loc[day,key])))
    result = pd.DataFrame(rows)
    summary = {'baseline_commit': BASELINE,
               'data_policy': 'revised-cache one-month-ahead diagnostic; not release-vintage validation',
               'targets': {}}
    for target, group in result.groupby('target'):
        common = group.pivot(index='date',columns='model',values='forecast').dropna().index
        summary['targets'][target] = {'attempted_dates': group.date.nunique(), 'common_dates': len(common)}
        for label, part in group[group.date.isin(common)].groupby('model'):
            summary['targets'][target][label] = {'overall': metrics(part), 'since_2025': metrics(part[part.date >= '2025-01-01'])}
    output = BACKTEST_DIR/'labor_predictor_alignment'
    output.mkdir(exist_ok=True)
    result.to_csv(output/'predictions.csv', index=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
