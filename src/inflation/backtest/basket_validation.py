"""Reconstruction and paired forecast validation of an explicit CPI partition.

Research only: fixed 2024 weights and revised data, never a historical-vintage
claim. Does not write production forecasts, calibration sources or model files.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inflation.backtest.walk_forward import run_backtest
from inflation.data.transforms import compute_all_residuals
from inflation.models.aggregator import Aggregator
from inflation.models.model_registry import load_config, build_item_configs
from shared.calibration import Calibrator, ErrorStore
from shared.paths import ROOT

OUTPUT = ROOT/'results/backtest/inflation_basket_v1'
CANDIDATE = ROOT/'src/inflation/config/cpi_items_reconciled.yaml'


def inputs():
    macro = pd.read_csv(ROOT/'data/processed/inflation_monthly.csv', index_col='date', parse_dates=True)
    levels_path = OUTPUT/'supplemental_levels.csv'
    receipt = json.loads((OUTPUT/'supplemental_manifest.json').read_text())
    if hashlib.sha256(levels_path.read_bytes()).hexdigest() != receipt['sha256']:
        raise ValueError('Supplemental CPI input checksum mismatch')
    extra = pd.read_csv(levels_path, index_col='date', parse_dates=True).asfreq('MS')
    # Preserve all original data and dates. New reference series cannot extend
    # the scored target window or replace common cached series with newer vintages.
    for col in extra:
        macro[col] = extra[col].reindex(macro.index)
        macro[col+'_yoy'] = extra[col].pct_change(12, fill_method=None).mul(100).reindex(macro.index)
    return macro


def reconstruction(macro, config):
    frame = compute_all_residuals(macro, config)
    configs = build_item_configs(config)
    agg = Aggregator(configs, config['groups'])
    targets = pd.DataFrame({key: frame.get(cfg.target_col, pd.Series(np.nan, index=frame.index))
                            for key, cfg in configs.items()})
    valid = np.isfinite(targets).all(axis=1)
    rows = []
    for date, items in targets.loc[valid].iterrows():
        rows.append({'date': date, 'headline': agg.headline(items.to_dict()),
                     'core': agg.core(items.to_dict()), 'actual_headline': frame.loc[date, 'cpi_yoy'],
                     'actual_core': frame.loc[date, 'core_cpi_yoy']})
    return pd.DataFrame(rows)


def metrics(frame, forecast=False):
    rows = []
    for window, start in [('all', '1900-01-01'), ('since2023', '2023-01-01'), ('shock2020_2021', '2020-01-01')]:
        date = frame.forecast_date if forecast else frame.date
        mask = date >= start
        if window == 'shock2020_2021':
            mask &= date < '2022-01-01'
        for horizon in ((1, 2, 3) if forecast else (0,)):
            data = frame[mask & (frame.horizon.eq(horizon) if forecast else True)]
            for target in ['headline', 'core']:
                err = data[('predicted_' if forecast else '')+target] - data['actual_'+target]
                row = dict(window=window, horizon=horizon, target=target, n=len(data),
                           mae=err.abs().mean(), rmse=np.sqrt((err**2).mean()), bias=err.mean())
                if forecast:
                    lo, hi = data[target+'_lower'], data[target+'_upper']
                    actual = data['actual_'+target]
                    row.update(bootstrap_coverage=((lo <= actual) & (actual <= hi)).mean(),
                               bootstrap_width=(hi-lo).mean(),
                               bootstrap_interval_score=((hi-lo)+20*(lo-actual).clip(lower=0)+20*(actual-hi).clip(lower=0)).mean())
                rows.append(row)
    return rows


def run():
    macro_path = ROOT/'data/processed/inflation_monthly.csv'
    files = [macro_path, CANDIDATE, OUTPUT/'supplemental_levels.csv', OUTPUT/'supplemental_manifest.json',
             *sorted((ROOT/'src/inflation').rglob('*.py')), *sorted((ROOT/'src/inflation/config').glob('*.yaml')),
             ROOT/'src/shared/ridge_fit.py', ROOT/'src/shared/calibration.py']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    macro = inputs()
    configs = {'baseline': load_config(), 'candidate': load_config(CANDIDATE)}
    recon = {k: reconstruction(macro, c) for k, c in configs.items()}
    common = pd.Index(recon['baseline'].date).intersection(recon['candidate'].date)
    summaries = []
    for name, frame in recon.items():
        frame = frame[frame.date.isin(common)]
        frame.to_csv(OUTPUT/f'{name}_reconstruction.csv', index=False)
        summaries.extend([{**row, 'policy': name} for row in metrics(frame)])
    pd.DataFrame(summaries).to_csv(OUTPUT/'reconstruction_summary.csv', index=False)
    forecasts = {}
    scores, calibration_meta = [], {}
    for name, config in configs.items():
        predictions = run_backtest(macro, config, n_boot=1000)
        predictions['basket_version'] = config['meta'].get('basket_version', 'legacy_17')
        predictions.to_csv(OUTPUT/f'{name}_forecasts.csv', index=False)
        forecasts[name] = predictions
        scores.extend([{**row, 'policy': name} for row in metrics(predictions, forecast=True)])
        # Rebuild both target error stores in this isolated research directory.
        # Never feed this candidate into production's core-v2/headline stores.
        error_frames = []
        calibration_meta[name] = {}
        for target in ['headline', 'core']:
            errors = pd.DataFrame({'date': predictions.forecast_date, 'horizon': predictions.horizon,
                                  'error': predictions['actual_'+target]-predictions['predicted_'+target]})
            store = ErrorStore(errors, exclude_windows=[('2020-03-01','2021-06-01')])
            cal = Calibrator(store=store, use_vol=True, meta={'basket_version': predictions.basket_version.iloc[0]})
            calibration_meta[name][target] = {'n': store.n(), 'illustrative_h1_interval_at_3': cal.interval(3., 1)}
            error_frames.append(store.frame.assign(target=target, basket_version=predictions.basket_version.iloc[0]))
        pd.concat(error_frames).to_csv(OUTPUT/f'{name}_research_errors.csv', index=False)
    pd.testing.assert_frame_equal(forecasts['baseline'][['train_end','forecast_date','horizon']],
                                  forecasts['candidate'][['train_end','forecast_date','horizon']])
    if hashes != {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}:
        raise ValueError('Inputs or code changed during validation')
    pd.DataFrame(scores).to_csv(OUTPUT/'forecast_summary.csv', index=False)
    report = {'research_only': True, 'reconstruction_common_dates': len(common),
              'forecast_common_rows': len(forecasts['baseline']), 'hashes': hashes,
              'calibration': calibration_meta,
              'limitations': ['Fixed December 2024 weights used before and after their publication; not vintage evidence.',
                              'New parent series are revised data retrieved September 2026; common series unchanged.',
                              'Partition identities are constructed; reconstruction is scored against independent headline/core indexes.',
                              'Production monthly training remains frozen; this expanding-origin replay is research only.',
                              'No production basket or calibration promotion.'],
              'reconstruction_summary': summaries, 'forecast_summary': scores}
    (OUTPUT/'report.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(scores).query("window == 'since2023'").to_string(index=False))


if __name__ == '__main__':
    run()
