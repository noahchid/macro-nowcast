"""Item 35: government bridge robustness candidates on item 25's component grid.

Pre-registered in docs/GDP_GOVERNMENT_VALIDATION.md (item 35 section). Research
only: no production models, configuration or caches are written.
"""
from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT
from gdp.backtest.government_validation import baselines
from gdp.backtest.source_contract_report import first_government_growth
from gdp.data.transforms import build_bridge_quarterly
from gdp.data.vintage_inputs import GDPVintageInputs
from gdp.models.bridge_model import BridgeModel, ComponentConfig

OUTPUT = ROOT / 'results/backtest/government_validation/robustness'
GRID = ROOT / 'results/backtest/cadence/gdp/predictions.csv'
POLICIES = ('primary', 'clip', 'range_gate', 'no_fiscal')


def used_features(model, panel):
    """Feature values the last forecast actually used, keyed like model.feature_cols."""
    calendar = model._calendar_panel(panel)
    values = {}
    for entry in model.last_feature_audit:
        used = entry.get('used_quarter')
        values[entry['feature']] = (float(calendar.loc[pd.Timestamp(used), entry['source']])
                                    if used is not None else np.nan)
    return values


def training_ranges(model, panel, train_end):
    X = model.prepare_features(panel)
    X = X[X.index <= pd.Timestamp(train_end)]
    exogenous = [c for c in model.feature_cols if not c.startswith(f'{model.config.key}_ar')]
    return {c: (float(X[c].min()), float(X[c].max())) for c in exogenous}


def robust_forecasts(panel, quarter, train_end, config, exclude_quarters):
    primary = BridgeModel(replace(config, release_fallback_predictors=[]), exclude_quarters=exclude_quarters)
    out = {p: np.nan for p in POLICIES}
    out.update(out_of_range=[], inputs={})
    if primary.fit(panel, str(train_end)):
        out['primary'] = primary.forecast_one(panel, quarter)
        if np.isfinite(out['primary']) and not primary._using_fallback:
            features = used_features(primary, panel)
            ranges = training_ranges(primary, panel, train_end)
            clipped = dict(features)
            for column, (lo, hi) in ranges.items():
                if np.isfinite(features.get(column, np.nan)) and not lo <= features[column] <= hi:
                    out['out_of_range'].append(column)
                    clipped[column] = min(max(features[column], lo), hi)
            out['inputs'] = features
            out['clip'] = primary.predict_value(clipped)
            out['range_gate'] = (baselines(panel, quarter)['released_mean4_bounded']
                                 if out['out_of_range'] else out['primary'])
        else:
            out['clip'] = out['range_gate'] = out['primary']
    reduced = replace(config, predictors=[p for p in config.predictors if p.get('name') != 'federal_expenditures'],
                      release_fallback_predictors=[])
    model = BridgeModel(reduced, exclude_quarters=exclude_quarters)
    if model.fit(panel, str(train_end)):
        out['no_fiscal'] = model.forecast_one(panel, quarter)
    return out


def windows(quarters):
    q = pd.Series(quarters)
    return {'all': q.notna(), 'excluding2020': ~q.str.startswith('2020'), '2020': q.str.startswith('2020'),
            'since2023': q >= '2023-Q1'}


def score(rows):
    records = []
    for window, mask in windows(rows.quarter).items():
        part = rows[mask.to_numpy() & np.isfinite(rows[list(POLICIES) + ['actual_first']]).all(axis=1).to_numpy()]
        for policy in POLICIES:
            err = part[policy] - part.actual_first
            records.append(dict(window=window, policy=policy, n=len(part), quarters=part.quarter.nunique(),
                                mae=float(err.abs().mean()), rmse=float(np.sqrt((err ** 2).mean())),
                                bias=float(err.mean())))
    oor = rows[rows.out_of_range_count > 0]
    oor = oor[np.isfinite(oor[list(POLICIES) + ['actual_first']]).all(axis=1)]
    for policy in POLICIES:
        err = oor[policy] - oor.actual_first
        records.append(dict(window='out_of_range_dates', policy=policy, n=len(oor), quarters=oor.quarter.nunique(),
                            mae=float(err.abs().mean()) if len(oor) else np.nan,
                            rmse=float(np.sqrt((err ** 2).mean())) if len(oor) else np.nan,
                            bias=float(err.mean()) if len(oor) else np.nan))
    return pd.DataFrame(records)


REPLAY = ROOT / 'results/backtest/gdp_vintages/predictions.csv'


def headline_arms(rows, replay, gov_weight):
    """Replace the replay's government forecast; headline moves by bridge weight x share x change."""
    replay = replay.assign(q=pd.PeriodIndex(pd.to_datetime(replay.quarter), freq='Q').strftime('%Y-Q%q'),
                           ref_date=pd.to_datetime(replay.ref_date).dt.strftime('%Y-%m-%d'))
    replay['grid_gov'] = replay.component_forecasts.map(
        lambda s: json.loads(s).get('government', np.nan) if isinstance(s, str) else np.nan)
    merged = rows.merge(replay[['q', 'ref_date', 'nowcast', 'bridge_weight', 'grid_gov', 'actual_advance']],
                        left_on=['quarter', 'ref_date'], right_on=['q', 'ref_date'], how='inner', validate='one_to_one')
    if len(merged) != len(rows):
        raise ValueError('Every government screen date must exist in the replay grid')
    scale = merged.bridge_weight.fillna(0.) * gov_weight
    out = merged[['quarter', 'ref_date', 'actual_advance', 'out_of_range_count']].copy()
    out['current'] = merged.nowcast
    for policy in POLICIES:
        out[policy] = merged.nowcast + scale * (merged[policy] - merged.grid_gov)
    return out


def headline_score(arms):
    records = []
    for window, mask in windows(arms.quarter).items():
        part = arms[mask.to_numpy() & np.isfinite(arms[['current', *POLICIES, 'actual_advance']]).all(axis=1).to_numpy()]
        for arm in ('current', *POLICIES):
            err = part[arm] - part.actual_advance
            records.append(dict(window=window, arm=arm, n=len(part), mae=float(err.abs().mean()),
                                rmse=float(np.sqrt((err ** 2).mean()))))
    return pd.DataFrame(records)


def decide(rows, summary, headline):
    """Pre-registered rule for the two safeguards (no_fiscal is research-only)."""
    comp = summary.set_index(['window', 'policy']).mae
    head = headline.set_index(['window', 'arm']).mae
    in_range = rows[rows.out_of_range_count == 0]
    out = {}
    for policy in ('clip', 'range_gate'):
        unchanged = bool(np.allclose(in_range[policy], in_range.primary, equal_nan=True))
        better = bool(comp[('out_of_range_dates', policy)] < comp[('out_of_range_dates', 'primary')])
        headline_ok = all(head[(w, policy)] <= head[(w, 'primary')] for w in ('all', 'since2023'))
        out[policy] = dict(in_range_unchanged=unchanged, better_out_of_range=better,
                           headline_not_worse=bool(headline_ok), eligible=unchanged and better and headline_ok)
    return out


def run(output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provider = GDPVintageInputs()
    if provider.errors:
        raise ValueError(f'Unverified required vintage caches: {provider.errors}')
    cfg = provider.config
    config = ComponentConfig.from_yaml('government', cfg['components']['government'])
    start = pd.Period(cfg['meta']['train_start'], freq='Q').start_time
    grid = pd.read_csv(GRID)
    grid = grid[grid.days_to_release > 0]
    outcomes = {q: first_government_growth(provider, pd.Period(q.replace('-', ''), freq='Q').start_time)
                for q in grid.quarter.unique()}
    rows = []
    for i, r in enumerate(grid.itertuples()):
        quarter = pd.Period(r.quarter.replace('-', ''), freq='Q').start_time
        ref = pd.Timestamp(r.ref_date)
        monthly, targets, _, _ = provider.snapshot(ref)
        monthly = monthly[monthly.index < quarter + pd.offsets.QuarterBegin(startingMonth=1)]
        targets = targets.copy()
        targets.loc[targets.index >= quarter, :] = np.nan
        known = targets.index[np.isfinite(targets.gdp_growth)]
        panel = build_bridge_quarterly(monthly).join(targets).loc[start:]
        result = robust_forecasts(panel, quarter, known.max(), config, cfg['meta']['exclude_quarters'])
        actual, release = outcomes[r.quarter]
        rows.append(dict(quarter=r.quarter, ref_date=str(ref.date()), actual_first=actual,
                         **{p: result[p] for p in POLICIES}, out_of_range=json.dumps(result['out_of_range']),
                         out_of_range_count=len(result['out_of_range']), inputs=json.dumps(result['inputs'])))
        if i % 50 == 0:
            print(f'government robustness {i + 1}/{len(grid)}', flush=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(output / 'predictions.csv', index=False)
    summary = score(rows)
    summary.to_csv(output / 'summary.csv', index=False)
    import yaml
    weight = yaml.safe_load((ROOT / 'src/gdp/config/gdp_components.yaml').read_text())['components']['government']['weight']
    arms = headline_arms(rows, pd.read_csv(REPLAY), weight)
    headline = headline_score(arms)
    arms.to_csv(output / 'headline_arms.csv', index=False)
    headline.to_csv(output / 'headline_summary.csv', index=False)
    decision = decide(rows, summary, headline)
    (output / 'decision.json').write_text(json.dumps(decision, indent=2))
    return rows, summary, headline, decision


if __name__ == '__main__':
    rows, summary, headline, decision = run()
    print(summary.pivot_table(index='window', columns='policy', values='mae').round(3).to_string())
    print(headline.pivot_table(index='window', columns='arm', values='mae').round(3).to_string())
    print(json.dumps(decision, indent=2))
    print('out-of-range dates:', int((rows.out_of_range_count > 0).sum()))
