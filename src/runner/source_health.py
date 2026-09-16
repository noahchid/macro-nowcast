"""Read-only per-series source health using explicit conservative cadence policies.

Expected dates are operational estimates, not official release-calendar dates.
Reference periods never imply daily update requirements for monthly/quarterly
series. Latest finite observations are assessed separately for every raw input.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from shared.paths import DATA_PROC, ROOT

MONTHLY_LAGS = {'PAYEMS': 12, 'UNRATE': 12, 'MANEMP': 12, 'TEMPHELPS': 12,
    'CES0500000003': 12, 'AWHAETP': 12, 'CPIAUCSL': 22, 'CPILFESL': 22,
    'PCEPI': 40, 'PCEPILFE': 40, 'PCEC96': 40, 'PI': 40,
    'WHLSLRIMSA': 50, 'RETAILIMSA': 50, 'MNFCTRIMSA': 50, 'MNFCTRSMSA': 50,
    'BOPGSTB': 45, 'JTSJOL': 45, 'JTSHIL': 45, 'JTSLDL': 45, 'JTSQUR': 45,
    'CSUSHPISA': 65}
CLAIMS = {'ICSA': ('icsa', 12), 'CCSA': ('ccsa', 19), 'IURSA': ('insured_urate', 19)}


def check_series(frame, system, series, today, cadence=None, fred_id=None,
                 cache=None, column=None, lag_days=None, business_days=None,
                 expected_by=None):
    """Assess one raw series. Caller overrides may supply a known next-release date.

    `expected_by` is a date-only deadline with the entire day allowed for ingestion.
    Missing/nonfinite series remain missing even when their cadence is unknown.
    """
    today = pd.Timestamp(today).normalize()
    if today.tzinfo is not None:
        today = today.tz_localize(None)
    result = dict(system=system, series=series, fred_id=fred_id, cache=str(cache) if cache else None,
        last_observation=None, expected_by=None, status='missing', reason='',
        policy_basis='estimated cadence; not an official release calendar', cadence=cadence)
    col = column or series
    if col not in frame:
        result['reason'] = f'Configured raw series column {col} is absent from cache.'
        return result
    values = pd.to_numeric(frame[col], errors='coerce')
    dates = pd.to_datetime(frame.index, errors='coerce')
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    valid = np.isfinite(values.to_numpy()) & ~dates.isna() & (dates <= today)
    if not valid.any():
        result['reason'] = 'No finite observation dated on or before the evaluation date.'
        return result
    last = dates[valid].max().normalize()
    result['last_observation'] = str(last.date())
    if expected_by is not None:
        due = pd.Timestamp(expected_by).normalize()
        result['policy_basis'] = 'caller-supplied release deadline; release day ingestion grace included'
    elif cadence == 'weekly' and fred_id in CLAIMS:
        from labor.daily_update import claims_freshness_warnings
        name, limit = CLAIMS[fred_id]
        # Feed the same finite available observations to the existing claims rule.
        clean = pd.DataFrame({name: values.to_numpy()[valid]}, index=dates[valid])
        notices = claims_freshness_warnings(clean, today)
        relevant = [notice for notice in notices if f': {name} ' in notice]
        due = last+pd.Timedelta(days=limit)
        result.update(expected_by=str(due.date()), status='overdue' if relevant else 'ok',
            reason=relevant[0] if relevant else 'Within existing claims publication-lag and release-day grace window.',
            policy_basis='existing claims freshness rule: publication lag, weekly cadence, and release-day grace')
        return result
    elif cadence == 'monthly':
        lag = MONTHLY_LAGS.get(fred_id, 45) if lag_days is None else lag_days
        # Next reference month must end before its conservative publication window.
        due = (last.to_period('M')+1).end_time.normalize()+pd.Timedelta(days=lag)
    elif cadence == 'quarterly':
        lag = 40 if lag_days is None else lag_days
        due = (last.to_period('Q')+1).end_time.normalize()+pd.Timedelta(days=lag)
    elif cadence == 'daily':
        # H.10 dollar-index observations are daily but distributed in weekly
        # releases; allow one extra business day for holiday/ingestion timing.
        tolerance = (7 if fred_id == 'DTWEXBGS' else 3) if business_days is None else business_days
        due = last+pd.offsets.BDay(tolerance)
        result['policy_basis'] = 'estimated business-day tolerance; weekends excluded, no official holiday calendar'
    elif cadence == 'weekly':
        due = last+pd.Timedelta(days=14 if lag_days is None else lag_days)
    else:
        result.update(status='unknown', reason='Observation exists but no supported update cadence is configured.')
        return result
    result.update(expected_by=str(due.date()), status='overdue' if today > due else 'ok',
        reason=('Expected next observation by estimated deadline; cache has not advanced.' if today > due
                else 'Latest observation remains within its cadence and publication-lag allowance.'))
    return result


def source_specs():
    """Configured raw series and actual cache locations; no provider calls."""
    from labor.data.fred_fetcher import _collect_fred_series as labor_collect, _load_config as labor_config
    from gdp.data.fred_fetcher import _collect_fred_series as gdp_collect, _load_config as gdp_config
    from inflation.data.fred_fetcher import _collect_fred_series as inflation_collect, _load_config as inflation_config
    specs = []
    for system, mapping in [('labor', labor_collect(labor_config())), ('gdp', gdp_collect(gdp_config()))]:
        for name, sid in mapping.items():
            # Labor's monthly collector also fetches weekly CCSA/ICSA as monthly
            # samples. Monitor those stored representations as monthly, alongside
            # the genuine weekly cache below.
            specs.append(dict(system=system, series=name, fred_id=sid,
                cache=f'{system}_monthly.csv', cadence='quarterly' if sid == 'FGEXPND' else 'monthly',
                column='payems_level' if system == 'labor' and name == 'nfp' else name))
    monthly, daily_aggregates = inflation_collect(inflation_config())
    monthly['jolts_quits_rt'] = 'JTSQUR'
    for name, sid in {**monthly, **daily_aggregates}.items():
        specs.append(dict(system='inflation', series=name, fred_id=sid,
            cache='inflation_monthly.csv', cadence='monthly',
            lag_days=10 if name in daily_aggregates else None))
    for system in ('labor', 'gdp', 'inflation'):
        config = yaml.safe_load((ROOT/f'src/{system}/config/daily_sources.yaml').read_text())
        for group, cache in [('daily_fred', f'{system}_daily_hf.parquet'), ('weekly_fred', 'weekly_hf.parquet' if system == 'labor' else f'{system}_daily_hf.parquet')]:
            for name, spec in config.get(group, {}).items():
                specs.append(dict(system=system, series=name, fred_id=spec.get('id'), cache=cache,
                                  cadence=spec.get('freq')))
        for name, spec in config.get('external_stubs', {}).items():
            if spec.get('status') == 'active' and spec.get('col_name'):
                specs.append(dict(system=system, series=spec['col_name'], fred_id=spec.get('series'),
                    cache=f'{system}_daily_hf.parquet',
                    cadence=spec.get('freq')))
    # External loaders append reference-month data to the inflation monthly frame.
    specs.extend([dict(system='inflation', series='manheim', column='manheim_yoy', fred_id=None, cache='inflation_monthly.csv', cadence='monthly')])
    config = gdp_config()
    for key in list(config['components'])+['gdp']:
        specs.append(dict(system='gdp', series=f'{key}_growth', fred_id=None,
                          cache='gdp_quarterly.csv', cadence='quarterly'))
    return specs


def source_health_checks(data_dir=DATA_PROC, today=None, policy_overrides=None):
    """Read each cache once; overrides keyed by (system, series, cache) or FRED id.

    Overrides accept cadence, lag_days, business_days, expected_by. Supply actual
    calendar deadlines explicitly; historical GDP release caches do not establish
    the next unreleased quarter's official deadline and are not extrapolated.
    """
    today = today or pd.Timestamp.now(tz='America/New_York').date()
    data_dir = Path(data_dir)
    overrides = policy_overrides or {}
    from inflation.data.fred_fetcher import _load_config as inflation_config
    zori_active = any(pred.get('name', '').startswith('zori')
        for item in inflation_config().get('items', {}).values()
        for pred in item.get('model', {}).get('predictors', []))
    loaded, errors, checks = {}, {}, []
    for spec in source_specs():
        filename = spec['cache']
        if filename not in loaded:
            path = data_dir/filename
            try:
                loaded[filename] = (pd.read_parquet(path) if path.suffix == '.parquet'
                    else pd.read_csv(path, index_col=0, parse_dates=True)) if path.exists() else pd.DataFrame()
            except (ValueError, OSError, ImportError) as exc:
                loaded[filename] = pd.DataFrame()
                errors[filename] = type(exc).__name__
        policy = overrides.get((spec['system'], spec['series'], filename), overrides.get(spec['fred_id'], {}))
        source_frame = loaded[filename]
        electricity_daily = spec['series'] == 'electricity_price' and filename.endswith('.parquet')
        reference = None
        if electricity_daily:
            from inflation.data.daily_fetcher import source_observation_date
            eligible = source_frame.loc[source_frame.index <= pd.Timestamp(today)] if not source_frame.empty else source_frame
            reference = source_observation_date(eligible, 'electricity_price')
            source_frame = pd.DataFrame({'electricity_price': [1.]}, index=[reference]) if reference is not None else pd.DataFrame()
        result = check_series(source_frame, today=today, **(spec | policy))
        if electricity_daily and reference is None:
            result.update(status='unknown', reason='Original monthly observation date is unavailable; a successful FRED refresh is required. Daily forward-fill dates are not source dates.')
        result['scope'] = 'ancillary' if spec['system'] == 'inflation' and spec['series'] == 'zori' and not zori_active else 'configured_source'
        if result['scope'] == 'ancillary':
            result['active_predictor'] = False
            result['reason'] += ' ZORI is retired from automatic loading and is not a current shelter-model predictor.'
        if spec['series'] == 'electricity_price':
            result['active_predictor'] = True
        if filename in errors:
            result.update(status='unreadable', reason=f'Cache could not be read ({errors[filename]}).')
        checks.append(result)
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_PROC)
    parser.add_argument('--today')
    args = parser.parse_args()
    print(json.dumps(source_health_checks(args.data_dir, args.today), indent=2, allow_nan=False))
