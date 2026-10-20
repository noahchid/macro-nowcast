"""Observed and nowcast views share one trained model and one feature pipeline."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from shared.vintage import read_cache
from fed.data import SERIES, asof_series
from fed.model import FEATURES, features, nowcast_features, predict


def load_series(data_dir, day):
    sources = {
        'pce': [('inflation_monthly.csv', 'core_pce')],
        'cpi': [('inflation_monthly.csv', 'core_cpi')],
        'unemployment': [('labor_monthly.csv', 'unemployment')],
        'payrolls': [('labor_monthly.csv', 'payems_level')],
        'claims': [('weekly_hf.parquet', 'icsa'), ('inflation_daily_hf.parquet', 'icsa')],
        'gdp': [('gdp_quarterly.csv', 'gdp_growth')],
        'rate': [('labor_daily_hf.parquet', 'fed_target_upper')],
        'effr': [('labor_daily_hf.parquet', 'fed_effective')],
        'tips': [('inflation_daily_hf.parquet', 'breakeven_5y')],
        'yield2': [('labor_daily_hf.parquet', 'treasury_2y')],
        'credit': [('labor_daily_hf.parquet', 'baa_treasury_spread')],
    }
    frames, result, provenance, warnings = {}, {}, {}, []
    for name, paths in sources.items():
        candidates = []
        for filename, column in paths:
            path = data_dir / filename
            if not path.exists():
                continue
            if filename not in frames:
                frames[filename] = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path, index_col=0, parse_dates=True)
            frame = frames[filename]
            if column in frame:
                s = pd.to_numeric(frame[column], errors='coerce').dropna().sort_index()
                s = s.loc[:day.isoformat()]
                if len(s):
                    candidates.append((s, filename))
        # Reuse the release-vintage store fetched for model training when it is
        # fresher than an existing macro cache. This performs no network call.
        vintage = data_dir / 'fed_vintages' / f'{SERIES.get(name, "DFF")}.parquet'
        if vintage.exists():
            s = asof_series(read_cache(vintage, SERIES.get(name, "DFF")), pd.Timestamp(day) + pd.Timedelta(days=1))
            if name == 'gdp':
                s = ((s.pct_change(fill_method=None).add(1).pow(4)-1)*100).dropna()
            if len(s):
                candidates.append((s, str(vintage.relative_to(data_dir))))
        # GDP is dated by quarter start and the next quarter arrives ~210 days later
        # (longer when releases slip). Training uses the latest published GDP at any
        # age, so only a genuinely broken source (>300 days) is treated as stale.
        max_age = 100 if name in ('pce', 'cpi', 'unemployment', 'payrolls') else 300 if name == 'gdp' else 21 if name == 'claims' else 7
        candidates = [(s, source) for s, source in candidates if (day - s.index[-1].date()).days <= max_age]
        if not candidates:
            result[name] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            warnings.append(f'Fed observed input {name}: missing or stale.')
        else:
            # Prefer freshest; production cache wins ties over training vintages.
            s, source = max(candidates, key=lambda item: item[0].index[-1])
            result[name] = s
            provenance[name] = {'source': source, 'period': s.index[-1].date().isoformat()}
    return result, provenance, warnings


def views(data_dir, day, meeting, results):
    series, provenance, warnings = load_series(data_dir, day)
    empty = lambda name, reason: {'available': False, 'label': name, 'reason': reason, 'inputs': {}}
    observed = empty('Observed data', 'Trained model unavailable; run python -m fed.backtest.')
    nowcast = empty('With nowcasts', 'Observed-data model unavailable.')
    path = data_dir / 'fed_model.json'
    if path.exists():
        artifact = json.loads(path.read_text())
        if artifact['trained_through'] >= day.isoformat() or artifact.get('built_as_of', day.isoformat()) > day.isoformat():
            observed['reason'] = 'Model trained after this forecast cutoff; historical replay requires a historical fit.'
        elif all(not series[k].empty for k in ('pce', 'cpi', 'unemployment', 'rate')):
            x = features(series, (meeting - day).days)
            if all(np.isfinite(x[k]) for k in ('core_pce_yoy', 'core_cpi_yoy', 'unemployment_change', 'real_policy')):
                def view(label, values, kind):
                    return {'available': True, 'label': label, 'probabilities': predict(artifact, values),
                            'method': 'Regularized policy model · research' if kind == 'observed' else 'Same model with nowcast inputs · experimental',
                            'model_version': artifact['version'], 'training_hash': artifact['training_hash'],
                            'trained_through': artifact['trained_through'], 'provenance': provenance,
                            'imputed_features': [k for k,v in values.items() if not np.isfinite(v)],
                            'inputs': {k: {'value': float(v), 'period': 'current', 'kind': kind,
                                           'unit': 'K' if k == 'payrolls_3m' else 'days' if k == 'days_to_meeting' else 'pp'}
                                       for k, v in values.items() if np.isfinite(v)}}
                observed = view('Observed data', x, 'observed')
                enhanced, used = nowcast_features(x, series, results)
                if used:
                    nowcast = view('With nowcasts', enhanced, 'nowcast')
                    nowcast['nowcast_features'] = used
                    # Period metadata makes target rollovers visible in commentary.
                    for key in used:
                        system = 'inflation' if key == 'core_cpi_yoy' else 'gdp' if key == 'gdp_saar' else 'labor'
                        h = results[system].get('headline', {})
                        nowcast['inputs'][key]['period'] = str(h.get('target_month') or h.get('target_quarter') or str(results[system].get('date', 'current'))[:7])
                    for key in set(enhanced) - set(used):
                        if key in nowcast['inputs']:
                            nowcast['inputs'][key]['kind'] = 'observed'
                else:
                    nowcast = empty('With nowcasts', 'No usable nowcasts this run; observed estimate is shown separately.')
            else:
                observed['reason'] = 'Insufficient observed history for required transformations.'
        else:
            observed['reason'] = 'Fresh inflation, unemployment and target-rate observations required.'
    from fed.market import benchmark
    try:
        market = benchmark(data_dir, day, meeting, series)
    except (ValueError, KeyError, TypeError, OSError):
        market = empty('Market pricing', 'Market data could not be validated.')
    return {'observed': observed, 'nowcast': nowcast, 'market': market}, series['rate'], warnings
