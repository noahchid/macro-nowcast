"""Item 40: joint/propagated item bootstrap on item 28's release-causal panels.

Candidates and the replacement rule are pre-registered in
docs/INFLATION_JOINT_BOOTSTRAP.md. Research only; no production state is written.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from inflation.backtest import release_causal_probability as rcp
from inflation.data.released_panel import first_release_targets
from inflation.data.vintage_fetch import load_cached
from inflation.backtest.joint_bootstrap import joint_draws
from inflation.models.model_registry import load_config
from inflation.nowcast.calibration_store import PROB_THRESHOLDS
from shared.paths import BACKTEST_DIR, ROOT
from shared.signal import _json_safe

CANDIDATES = {'joint': (True, False), 'independent_path': (False, True), 'joint_path': (True, True)}
POLICIES = ['independent'] + list(CANDIDATES)
PANELS = ('production_frozen', 'causal_expanding')


def item_steps(models, macro, target):
    """Months from each item's last observed as-of value to the target month."""
    steps = {}
    for key, model in models.items():
        known = macro.get(model.target_col, pd.Series(dtype=float)).dropna()
        if known.empty:
            steps[key] = 0
            continue
        last = pd.Timestamp(known.index.max()).to_period('M')
        steps[key] = max(0, (pd.Timestamp(target).to_period('M') - last).n)
    return steps


def candidate_draws(models, aggregator, fc, macro, target, n_boot):
    points = {key: float(fc.loc[target, f'{key}_fc']) for key in models if f'{key}_fc' in fc.columns}
    steps = item_steps(models, macro, target)
    out = {}
    for name, (joint, propagate) in CANDIDATES.items():
        draws, info = joint_draws(models, points, steps, n_boot, np.random.default_rng(40),
                                  joint=joint, propagate=propagate)
        info['max_steps'] = max(steps.values()) if steps else 0
        out[name] = {'headline': aggregator.aggregate_samples(draws, include_energy=True),
                     'core': aggregator.aggregate_samples(draws, include_energy=False), 'info': info}
    return out


def attach_actuals(rows, targets):
    for series in ('headline', 'core'):
        table = targets[(targets.series == series) & targets.certified_first_release]
        rows = rows.merge(table[['target_month', 'first_release_yoy']].rename(
            columns={'first_release_yoy': f'{series}_actual'}), on='target_month', how='left')
    return rows


def _bounds(rows, series, policy, conf):
    prefix = '' if series == 'headline' else 'core_'
    name = 'bootstrap' if policy == 'independent' else policy
    return rows[f'{prefix}{name}_lower_{conf}'], rows[f'{prefix}{name}_upper_{conf}']


def score(rows):
    records = []
    for series in ('headline', 'core'):
        actual = rows[f'{series}_actual']
        for conf in rcp.CONFIDENCES:
            cols = [c for p in POLICIES for c in _bounds(rows, series, p, conf)]
            valid = actual.notna() & np.isfinite(pd.concat(cols, axis=1)).all(axis=1)
            alpha = 1 - conf
            for policy in POLICIES:
                lo, hi = (b[valid] for b in _bounds(rows, series, policy, conf))
                y = actual[valid]
                width = hi - lo
                penalty = (2 / alpha) * ((lo - y).clip(lower=0) + (y - hi).clip(lower=0))
                records.append(dict(series=series, confidence=conf, policy=policy, n=int(valid.sum()),
                                    coverage=float(y.between(lo, hi).mean()), width=float(width.mean()),
                                    interval_score=float((width + penalty).mean())))
    return pd.DataFrame(records)


def brier(rows):
    records = []
    actual = rows['headline_actual']
    for threshold in PROB_THRESHOLDS:
        key = f'prob_gt_{threshold:.2f}'
        cols = [key] + [f'{p}_{key}' for p in CANDIDATES]
        valid = actual.notna() & np.isfinite(rows[cols]).all(axis=1)
        event = (actual[valid] > threshold).astype(float)
        if not (0 < event.sum() < len(event)):
            continue  # no events or no nonevents: no tail evidence
        for policy in POLICIES:
            column = key if policy == 'independent' else f'{policy}_{key}'
            records.append(dict(threshold=threshold, policy=policy, n=int(valid.sum()), events=int(event.sum()),
                                brier=float(((rows.loc[valid, column] - event) ** 2).mean())))
    return pd.DataFrame(records)


def decide(intervals):
    """Pre-registered replacement rule on 90% interval score."""
    table = intervals[intervals.confidence == 0.9].set_index(['panel', 'series', 'policy']).interval_score
    passing = {}
    for policy in CANDIDATES:
        ok = all(table[('causal_expanding', s, policy)] < table[('causal_expanding', s, 'independent')] and
                 table[('production_frozen', s, policy)] <= 1.10 * table[('production_frozen', s, 'independent')]
                 for s in ('headline', 'core'))
        if ok:
            passing[policy] = float(sum(table[('causal_expanding', s, policy)] for s in ('headline', 'core')))
    return {'passing': sorted(passing), 'selected': min(passing, key=passing.get) if passing else None}


def run(output=BACKTEST_DIR / 'inflation_joint_bootstrap', n_boot=rcp.N_BOOT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames, _ = load_cached()
    config = load_config()
    targets = first_release_targets(frames)
    all_rows, intervals, briers = [], [], []
    for name in PANELS:
        rows, _, meta = rcp.run_panel(frames, rcp.PANELS[name], config=config, targets=targets,
                                      n_boot=n_boot, extra_draws=candidate_draws)
        rows = attach_actuals(rows.assign(panel=name), targets)
        all_rows.append(rows)
        intervals.append(score(rows).assign(panel=name))
        briers.append(brier(rows).assign(panel=name))
    rows = pd.concat(all_rows, ignore_index=True)
    intervals = pd.concat(intervals, ignore_index=True)
    briers = pd.concat(briers, ignore_index=True)
    rows.to_csv(output / 'rows.csv', index=False)
    intervals.to_csv(output / 'interval_summary.csv', index=False)
    briers.to_csv(output / 'brier_summary.csv', index=False)
    sources = [Path(__file__), ROOT / 'src/inflation/backtest/joint_bootstrap.py',
               ROOT / 'src/inflation/backtest/release_causal_probability.py', ROOT / 'docs/INFLATION_JOINT_BOOTSTRAP.md']
    diagnostics = [json.loads(v) for v in rows['joint_path_diagnostics'].dropna()]
    report = {'decision': decide(intervals), 'rows': {p: int((rows.panel == p).sum()) for p in PANELS},
              'max_steps_counts': pd.Series([d['max_steps'] for d in diagnostics]).value_counts().to_dict(),
              'joint_items_range': [min(len(d['joint_items']) for d in diagnostics),
                                    max(len(d['joint_items']) for d in diagnostics)],
              'independent_items_seen': sorted({k for d in diagnostics for k in d['independent_items']}),
              'constant_items_seen': sorted({k for d in diagnostics for k in d['constant_items']}),
              'intervals': intervals.to_dict('records'), 'brier': briers.to_dict('records'),
              'input_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(
                  (p.read_text().split('\n## Results', 1)[0] if p.suffix == '.md' else p.read_text()).encode()
              ).hexdigest() for p in sources}}
    (output / 'report.json').write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    result = run()
    print(json.dumps(result['decision']))
    frame = pd.DataFrame(result['intervals'])
    print(frame[frame.confidence == 0.9].round(3).to_string(index=False))
