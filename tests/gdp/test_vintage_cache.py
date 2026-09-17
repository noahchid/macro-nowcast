import pandas as pd
import pytest
from gdp.data.vintage_cache import load_releases
from gdp.backtest.gdpnow_benchmark import gdpnow_asof, ar1_forecast
from gdp.data.advance_gdp import outcome_table


def test_cache_roundtrip_and_explicit_refresh(tmp_path):
    class Fake:
        calls = 0
        def get_series_all_releases(self, series):
            self.calls += 1
            return pd.DataFrame({'date': ['2025-01-01'] * 3,
                                 'realtime_start': ['2025-02-01', '2025-01-01', '2025-01-15'],
                                 'value': [3., 1., '.']})
    fake = Fake()
    frame = load_releases('GDPNOW', tmp_path, fred=fake)
    assert fake.calls == 1 and len(frame) == 3
    back = load_releases('GDPNOW', tmp_path, fred=fake)
    assert fake.calls == 1
    assert pd.isna(gdpnow_asof(back.iloc[::-1], pd.Timestamp('2025-01-01'), pd.Timestamp('2025-01-20')))
    assert pd.isna(gdpnow_asof(back, pd.Timestamp('2025-01-01'), pd.Timestamp('2025-02-01')))
    assert gdpnow_asof(back, pd.Timestamp('2025-01-01'), pd.Timestamp('2025-02-02')) == 3.
    assert (tmp_path / 'GDPNOW.manifest.json').exists()
    load_releases('GDPNOW', tmp_path, refresh=True, fred=fake)
    assert fake.calls == 2


def test_failed_refresh_preserves_cache(tmp_path):
    path = tmp_path / 'GDPNOW.csv'
    path.write_text('saved')
    class Empty:
        def get_series_all_releases(self, series):
            return pd.DataFrame(columns=['date', 'realtime_start', 'value'])
    with pytest.raises(ValueError, match='No valid'):
        load_releases('GDPNOW', tmp_path, refresh=True, fred=Empty())
    assert path.read_text() == 'saved'


def test_ar1_excludes_unreleased_and_outcome_adapter():
    dates = pd.to_datetime(['2024-07-01', '2024-10-01'])
    advance = pd.Series([2., 999.], index=dates)
    releases = pd.Series(pd.to_datetime(['2024-10-30', '2025-02-28']), index=dates)
    assert ar1_forecast(advance, pd.Timestamp('2025-01-01'), releases, pd.Timestamp('2025-02-01')) == 2.
    result = outcome_table(pd.DataFrame({'gdp_growth_advance': advance, 'advance_release_date': releases}), advance + 1)
    assert result.actual_first.tolist() == [2., 999.]
    assert result.actual_revised.tolist() == [3., 1000.]
    assert result.target_period.tolist() == ['2024-07-01', '2024-10-01']
