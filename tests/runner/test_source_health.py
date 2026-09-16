import numpy as np
import pandas as pd
from runner.source_health import check_series, source_specs


def frame(dates, values, col='x'):
    return pd.DataFrame({col: values}, index=pd.to_datetime(dates))


def test_quarterly_target_is_not_daily_stale():
    f=frame(['2026-04-01'],[2.])
    row=check_series(f,'gdp','x','2026-09-12',cadence='quarterly')
    assert row['status']=='ok'
    assert row['expected_by']=='2026-11-09'


def test_monthly_looks_at_each_finite_series_not_latest_frame_date():
    f=frame(['2026-01-01','2026-08-01'],[1.,np.inf]);f['other']=[1.,2.]
    row=check_series(f,'labor','x','2026-09-12',cadence='monthly',fred_id='PAYEMS')
    assert row['last_observation']=='2026-01-01'
    assert row['status']=='overdue'


def test_daily_weekend_and_ingestion_tolerance():
    f=frame(['2026-09-11'],[1.])
    assert check_series(f,'gdp','x','2026-09-14',cadence='daily')['status']=='ok'
    assert check_series(f,'gdp','x','2026-09-17',cadence='daily')['status']=='overdue'


def test_claims_existing_release_day_grace_and_finitefilter():
    f=frame(['2026-08-29','2026-09-05'],[200000.,np.inf],col='icsa')
    row=check_series(f,'labor','icsa','2026-09-10',cadence='weekly',fred_id='ICSA')
    assert row['status']=='ok'
    assert check_series(f,'labor','icsa','2026-09-11',cadence='weekly',fred_id='ICSA')['status']=='overdue'


def test_unknown_cadence_does_not_invent_date_and_missing_is_explicit():
    f=frame(['2026-08-01'],[1.])
    row=check_series(f,'gdp','x','2026-09-12')
    assert row['status']=='unknown'
    assert row['expected_by'] is None
    assert check_series(f,'gdp','missing','2026-09-12')['status']=='missing'


def test_future_observations_cannot_make_cache_healthy():
    f=frame(['2027-01-01'],[1.])
    assert check_series(f,'gdp','x','2026-09-12',cadence='monthly')['status']=='missing'


def test_known_calendar_override_is_not_labeled_estimate():
    f=frame(['2026-04-01'],[1.])
    row=check_series(f,'gdp','x','2026-09-12',cadence='quarterly',expected_by='2026-09-10')
    assert row['status']=='overdue'
    assert 'caller-supplied' in row['policy_basis']


def test_collector_aliases_and_quarterly_frequency_correction():
    specs=source_specs()
    assert next(s for s in specs if s['system']=='labor' and s['series']=='nfp')['column']=='payems_level'
    assert next(s for s in specs if s['fred_id']=='FGEXPND')['cadence']=='quarterly'


def test_weekly_published_daily_dollar_index_is_not_daily_overdue():
    f=frame(['2026-09-04'],[118.])
    row=check_series(f,'gdp','x','2026-09-12',cadence='daily',fred_id='DTWEXBGS')
    assert row['status']=='ok'
    assert row['expected_by']=='2026-09-15'


def test_stale_zori_is_retained_but_classified_ancillary(tmp_path,monkeypatch):
    import runner.source_health as health
    frame(['2025-12-01'],[2000.],col='zori').to_csv(tmp_path/'inflation_monthly.csv')
    monkeypatch.setattr(health,'source_specs',lambda:[dict(system='inflation',series='zori',fred_id=None,cache='inflation_monthly.csv',cadence='monthly')])
    check=health.source_health_checks(tmp_path,'2026-09-12')[0]
    assert check['status']=='overdue'
    assert check['scope']=='ancillary'
    assert check['active_predictor'] is False


def test_electricity_health_uses_reference_date_and_legacy_is_unknown(tmp_path, monkeypatch):
    import runner.source_health as health
    spec = dict(system='inflation', series='electricity_price', fred_id='APU000072610', cache='inflation_daily_hf.parquet', cadence='monthly')
    monkeypatch.setattr(health, 'source_specs', lambda: [spec])
    data = frame(['2026-09-16'], [.2], col='electricity_price')
    path = tmp_path/spec['cache']
    data.to_parquet(path)
    assert health.source_health_checks(tmp_path, '2026-09-16')[0]['status'] == 'unknown'
    data['electricity_price_source_date'] = pd.Timestamp('2026-01-01')
    data.to_parquet(path)
    result = health.source_health_checks(tmp_path, '2026-09-16')[0]
    assert result['last_observation'] == '2026-01-01'
    assert result['status'] == 'overdue'


def test_retired_zori_is_not_an_automatic_health_dependency():
    assert not any(s['series'] == 'zori' for s in source_specs())
