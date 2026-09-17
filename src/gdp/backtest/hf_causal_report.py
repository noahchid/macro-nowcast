"""Causal research screen of horizon-matched GDP HF residual adjustments.

Train on first-release errors whose labels were published before each forecast.
One nearest-horizon example per historical quarter avoids treating weekly runs
as independent macro observations. No deployment or calibration fit occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gdp.nowcast.hf_adjust import HFAdjuster, component_feature_map
from shared.paths import ROOT
from shared.signal import _json_safe


POLICIES = {'expanding': None, 'rolling20': 20}


def prepare_panel(panel):
    out = panel.copy()
    for name in ['forecast_date', 'target_quarter', 'label_release_date']:
        out[name] = pd.to_datetime(out[name])
    if out.duplicated(['component', 'target_quarter', 'forecast_date']).any():
        raise ValueError('Duplicate component forecast dates')
    out['elapsed_days'] = (out.forecast_date-out.target_quarter).dt.days
    # Outcomes are metadata, never inference inputs. Only genuine prerelease
    # forecast errors from primary bridges qualify for this residual experiment.
    return out.sort_values(['forecast_date', 'component', 'target_quarter']).reset_index(drop=True)


def training_rows(panel, current, features, window=None, min_obs=16):
    eligible = panel[(panel.component == current.component)
                     & (panel.horizon == current.horizon)
                     & (panel.baseline_kind == 'primary')
                     & (panel.target_quarter < current.target_quarter)
                     & (panel.forecast_date < current.forecast_date)
                     & (panel.forecast_date < panel.label_release_date)
                     & (panel.label_release_date < current.forecast_date)].copy()
    columns = ['baseline', 'actual_first'] + features
    if any(column not in eligible for column in columns):
        return eligible.iloc[:0]
    eligible = eligible[np.isfinite(eligible[columns].to_numpy(dtype=float)).all(axis=1)]
    eligible['distance'] = (eligible.elapsed_days-current.elapsed_days).abs()
    # Pick the closest available QTD age separately within each quarter. The
    # choice uses timestamps, not which historical error happened to fit best.
    eligible = eligible.sort_values(['target_quarter', 'distance', 'forecast_date'])
    eligible = eligible.drop_duplicates('target_quarter').sort_values('target_quarter')
    if window is not None:
        eligible = eligible.tail(window)
    return eligible


def gate_choice(history, current, min_quarters=8, minimum_gain=.05):
    if not history:
        return None, {'status': 'insufficient_released_validation', 'quarters': 0}
    past = pd.DataFrame(history)
    past = past[(past.component == current.component) & (past.horizon == current.horizon)
                & (past.target_quarter < current.target_quarter)
                & (past.label_release_date < current.forecast_date)]
    # Rank every candidate on the identical released dates, not merely on
    # whichever subset each policy happens to fit.
    shared = np.isfinite(past.actual_first) & np.isfinite(past.baseline)
    for policy in POLICIES:
        shared &= past[policy+'_fit'] & np.isfinite(past[policy])
    common = past[shared].copy()
    checks = {}
    for policy in POLICIES:
        good = common.copy()
        good['base_abs'] = abs(good.baseline-good.actual_first)
        good['candidate_abs'] = abs(good[policy]-good.actual_first)
        good['base_sq'] = (good.baseline-good.actual_first)**2
        good['candidate_sq'] = (good[policy]-good.actual_first)**2
        by_quarter = good.groupby('target_quarter')[['base_abs', 'candidate_abs', 'base_sq', 'candidate_sq']].mean()
        checks[policy] = {'quarters': len(by_quarter), **by_quarter.mean().to_dict()}
    eligible = {name: values for name, values in checks.items()
                if values['quarters'] >= min_quarters
                and values['candidate_abs'] < (1-minimum_gain)*values['base_abs']
                and values['candidate_sq'] <= values['base_sq']}
    receipt = {'schema_version': 2, 'denominator': 'shared_fitted_dates',
               'dates': len(common),
               'quarters': sorted(str(pd.Timestamp(q).date()) for q in common.target_quarter.unique()),
               'checks': checks}
    if not eligible:
        return None, {'status': 'no_released_skill_pass', **receipt}
    winner = min(eligible, key=lambda name: eligible[name]['candidate_abs']/eligible[name]['base_abs'])
    return winner, {'status': 'passed', 'selected': winner, **receipt}


def evaluate(panel, feature_map, *, min_obs=16, gate_quarters=8, clip_pp=1.5):
    panel = prepare_panel(panel)
    history = []
    eligible = panel[(panel.baseline_kind == 'primary') & np.isfinite(panel.baseline)
                     & (panel.forecast_date < panel.label_release_date)]
    for current in eligible.itertuples():
        features = sorted({'hf__'+f for f in feature_map.get(current.component, [])})
        row = {name: getattr(current, name) for name in ['component', 'target_quarter', 'forecast_date',
                                                        'label_release_date', 'horizon', 'baseline', 'actual_first']}
        for policy, window in POLICIES.items():
            row[policy], row[policy+'_fit'] = current.baseline, False
            training = training_rows(panel, current, features, window=window, min_obs=min_obs)
            row[policy+'_quarters'] = len(training)
            row[policy+'_latest_label_release'] = training.label_release_date.max() if len(training) else None
            row[policy+'_status'] = 'insufficient_training'
            row[policy+'_raw_adjustment'] = None
            row[policy+'_adjustment'] = 0.
            if not features or len(training) < min_obs:
                continue
            # Fit the same implementation intended for inference, with statistics
            # computed on this exact component/horizon sample by HFAdjuster v2.
            frame = training.set_index('target_quarter')[features]
            residual = (training.actual_first-training.baseline).set_axis(frame.index)
            model = HFAdjuster(min_obs=min_obs, clip_pp=clip_pp).fit(
                frame, {current.component: residual}, {current.component: features})
            state = {'schema_version': 1, 'research_only': True,
                     'component': current.component, 'horizon': int(current.horizon),
                     'forecast_date': str(current.forecast_date.date()),
                     'target_quarter': str(current.target_quarter.date()),
                     'policy': policy, 'model': model.to_dict(),
                     'training_quarters': [str(q.date()) for q in training.target_quarter],
                     'latest_label_release': str(training.label_release_date.max().date())}
            encoded = json.dumps(_json_safe(state), sort_keys=True, allow_nan=False)
            row[policy+'_state'] = encoded
            row[policy+'_state_sha256'] = hashlib.sha256(encoded.encode()).hexdigest()
            values = pd.Series({feature: getattr(current, feature, np.nan) for feature in features})
            adjusted, applied, _ = model.adjust({current.component: current.baseline}, values)
            diagnostic = model.last_diagnostics.get(current.component, {})
            row[policy+'_status'] = diagnostic.get('status', 'fit_unavailable')
            if not applied.get(current.component, False):
                continue
            row[policy] = adjusted[current.component]
            row[policy+'_fit'] = True
            row[policy+'_raw_adjustment'] = diagnostic.get('raw')
            row[policy+'_adjustment'] = adjusted[current.component]-current.baseline
            row[policy+'_coefficients'] = json.dumps(model.coefs[current.component], sort_keys=True)
            row[policy+'_means'] = json.dumps(model.component_means[current.component], sort_keys=True)
            row[policy+'_stds'] = json.dumps(model.component_stds[current.component], sort_keys=True)
            row[policy+'_training_quarters'] = json.dumps([str(q.date()) for q in training.target_quarter])
        selected, audit = gate_choice(history, current, min_quarters=gate_quarters)
        row['gated'] = row[selected] if selected and row[selected+'_fit'] else current.baseline
        row['gate_selected'] = selected if selected and row[selected+'_fit'] else None
        row['gate_audit'] = json.dumps(_json_safe(audit), sort_keys=True, allow_nan=False)
        history.append(row)
    return pd.DataFrame(history)


def summarize(predictions):
    rows = []
    for component, group in predictions.groupby('component'):
        for window, mask in [('all', pd.Series(True, index=group.index)),
                             ('since2023', group.target_quarter >= pd.Timestamp('2023-01-01'))]:
            data = group[mask & np.isfinite(group.actual_first)]
            for policy in ['baseline', *POLICIES, 'gated']:
                errors = data[policy]-data.actual_first
                quarter_mae = errors.abs().groupby(data.target_quarter).mean()
                rows.append({'component': component, 'window': window, 'policy': policy,
                             'dates': len(data), 'quarters': len(quarter_mae),
                             'mae': errors.abs().mean(), 'quarter_balanced_mae': quarter_mae.mean(),
                             'rmse': np.sqrt((errors**2).mean()), 'bias': errors.mean(),
                             'adjusted_dates': int((data[policy] != data.baseline).sum())})
    return pd.DataFrame(rows)


def run(panel_path=ROOT/'results/backtest/gdp_hf_causal/panel.csv',
        output=ROOT/'results/backtest/gdp_hf_causal/comparison'):
    panel_path, output = Path(panel_path), Path(output)
    config_path = ROOT/'src/gdp/config/daily_sources.yaml'
    daily_config = yaml.safe_load(config_path.read_text())
    manifest_path = panel_path.with_suffix('.manifest.json')
    manifest = json.loads(manifest_path.read_text())
    if hashlib.sha256(panel_path.read_bytes()).hexdigest() != manifest['panel_sha256']:
        raise ValueError('HF training panel checksum does not match manifest')
    sources = [panel_path, manifest_path, config_path, Path(__file__), ROOT/'src/gdp/nowcast/hf_adjust.py']
    frozen = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    result = evaluate(pd.read_csv(panel_path), component_feature_map(daily_config))
    if result.empty:
        raise ValueError('No eligible dated primary-bridge forecast rows')
    if frozen != {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}:
        raise ValueError('HF training input or implementation changed during evaluation')
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output/'predictions.csv', index=False)
    summary = summarize(result)
    summary.to_csv(output/'summary.csv', index=False)
    horizon_summary = pd.concat([summarize(group).assign(horizon=horizon)
                                 for horizon, group in result.groupby('horizon')], ignore_index=True)
    horizon_summary.to_csv(output/'horizon_summary.csv', index=False)
    report = {'policy': 'released_first_error_same_horizon_one_example_per_quarter',
              'gate_schema_version': 2, 'gate_denominator': 'shared_fitted_dates',
              'minimum_training_quarters': 16, 'rolling_quarters': 20,
              'minimum_gate_quarters': 8, 'gate_minimum_mae_gain': .05,
              'input_rows': len(pd.read_csv(panel_path)), 'evaluated_rows': len(result),
              'gated_adjustments': int(result.gate_selected.notna().sum()),
              'hashes': {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): frozen[str(p)] for p in sources},
              'summary': summary.to_dict('records'),
              'horizon_summary': horizon_summary.to_dict('records'),
              'fit_availability': result.groupby(['component','horizon'])[['expanding_fit','rolling20_fit']].sum().reset_index().to_dict('records'),
              'limitations': ['Research forecasts reconstructed from cached vintages, not emitted forecasts.',
                              'Per-date bridge refits, not exact production refit/cache history.',
                              'Monthly horizon buckets and nearest within-quarter age are approximate horizon matching.',
                              'Repeated forecast dates share outcomes; gate averages scores by economic quarter.',
                              'Hyperparameters fixed for this development screen, not an untouched holdout.',
                              'All released training quarters retained, including COVID; no outcome-based training exclusion.',
                              'No headline ensemble or uncertainty recalibration; no production promotion.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report), sort_keys=True, indent=2, allow_nan=False))
    return result, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, default=ROOT/'results/backtest/gdp_hf_causal/panel.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'results/backtest/gdp_hf_causal/comparison')
    args = parser.parse_args()
    _, summary = run(args.panel, args.output)
    print(summary.to_string(index=False))
