import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from inflation.data import daily_fetcher as daily
from inflation.data.eia_electricity import build_yoy_from_levels
from inflation.data.freshness import _last_obs_for_predictor


def test_fred_electricity_without_eia_key_and_parquet_provenance(monkeypatch, tmp_path):
    monkeypatch.delenv('EIA_API_KEY', raising=False)
    monkeypatch.setenv('FRED_API_KEY', 'test')
    monkeypatch.setattr('dotenv.load_dotenv', lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, 'fredapi', SimpleNamespace(Fred=lambda **k: SimpleNamespace(get_series=lambda *a, **k: pd.Series([2.], index=pd.to_datetime(['2026-09-16'])))))
    monkeypatch.setattr(daily.time, 'sleep', lambda *a: None)
    levels = pd.Series(np.arange(24)+100., index=pd.date_range('2024-02-01', periods=24, freq='MS'))
    monkeypatch.setattr('inflation.data.eia_electricity.fetch_electricity_price', lambda: levels)
    frame = daily.fetch_daily_fred({'daily_fred': {'oil': {'id': 'TEST'}}})
    assert frame.electricity_price.iloc[-1] == 123
    assert daily.get_data_freshness(frame)['electricity_price'] == pd.Timestamp('2026-01-01')
    assert not any(k.endswith('source_date') for k in daily.get_data_freshness(frame))
    path = tmp_path/'cache.parquet'
    daily.update_daily_hf(frame, path)
    loaded = daily.load_daily_hf(path)
    assert daily.get_data_freshness(loaded)['electricity_price'] == pd.Timestamp('2026-01-01')
    assert _last_obs_for_predictor('electricity_price_yoy', pd.DataFrame(), loaded) == pd.Timestamp('2026-01-01')
    # A failed electricity refresh cannot advance its source date.
    daily.update_daily_hf(pd.DataFrame({'oil': [3.]}, index=pd.to_datetime(['2026-09-17'])), path)
    assert daily.get_data_freshness(daily.load_daily_hf(path))['electricity_price'] == pd.Timestamp('2026-01-01')


def test_legacy_fill_does_not_claim_freshness_and_monthly_source_remains_usable():
    legacy = pd.DataFrame({'electricity_price': [1.], 'electricity_price_yoy': [2.]}, index=pd.to_datetime(['2026-09-16']))
    assert 'electricity_price' not in daily.get_data_freshness(legacy)
    monthly = pd.DataFrame({'electricity_price_yoy': [2.]}, index=pd.to_datetime(['2026-07-01']))
    assert _last_obs_for_predictor('electricity_price_yoy', monthly, legacy) == pd.Timestamp('2026-07-01')


def test_yoy_uses_calendar_months_without_compressing_gaps():
    levels = pd.Series(np.arange(25)+100., index=pd.date_range('2024-01-01', periods=25, freq='MS')).drop(pd.Timestamp('2024-02-01'))
    result = build_yoy_from_levels(levels)
    assert np.isclose(result.loc['2025-01-01'], 12.)
    assert np.isnan(result.loc['2025-02-01'])


def test_retired_zori_not_loaded_and_manheim_preserved(monkeypatch):
    from inflation.data import external_loaders as external
    monkeypatch.setattr(external, 'load_zori', lambda *a, **k: (_ for _ in ()).throw(AssertionError('retired loader called')))
    monkeypatch.setattr(external, 'load_manheim', lambda frame, **k: frame.assign(manheim_yoy=5.))
    result = external.load_all_external(pd.DataFrame({'zori': [1.], 'zori_yoy': [2.], 'other': [3.]}))
    assert set(result.columns) == {'other', 'manheim_yoy'}
