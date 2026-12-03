"""Release cadence, partial-provider failure, and production refresh wiring."""
from pathlib import Path
import importlib
import numpy as np
import pandas as pd
import pytest
from labor.daily_update import claims_freshness_warnings


def claims():
    return pd.DataFrame({'icsa': [210000., 206000.], 'ccsa': [1780000., np.nan],
                         'insured_urate': [1.2, np.nan]},
                        index=pd.to_datetime(['2026-08-22', '2026-08-29']))


def test_latest_published_claims_not_stale_before_next_release():
    assert claims_freshness_warnings(claims(), '2026-09-09') == []
    assert claims_freshness_warnings(claims(), '2026-09-10') == []
    assert len(claims_freshness_warnings(claims(), '2026-09-11')) == 3


def test_one_fresh_series_does_not_mask_stale_or_missing_claims():
    frame = claims()
    frame.loc[pd.Timestamp('2026-09-05'), 'ccsa'] = 1780000.
    warnings = claims_freshness_warnings(frame.drop(columns='insured_urate'), '2026-09-11')
    assert len(warnings) == 2
    assert 'icsa' in warnings[0] and 'insured_urate' in warnings[1]


@pytest.mark.parametrize('module,update', [
    ('labor.data.weekly_fetcher', 'update_weekly_hf'),
    ('labor.data.daily_fetcher', 'update_daily_hf'),
    ('gdp.data.daily_fetcher', 'update_daily_hf'),
    ('inflation.data.daily_fetcher', 'update_daily_hf'),
])
def test_partial_refresh_retains_other_series_and_accepts_revisions(tmp_path, module, update):
    path = tmp_path / 'cache.parquet'
    old = pd.DataFrame({'x': [1., 2.], 'y': [10., 20.]},
                       index=pd.date_range('2026-09-01', periods=2))
    old.to_parquet(path)
    new = pd.DataFrame({'x': [3., 4.]}, index=pd.date_range('2026-09-02', periods=2))
    result = getattr(importlib.import_module(module), update)(new, path)
    assert result.loc['2026-09-02', 'x'] == 3.
    assert result.loc['2026-09-02', 'y'] == 20.
    assert result.loc['2026-09-03', 'x'] == 4.
    pd.testing.assert_frame_equal(result, pd.read_parquet(path))


def test_monthly_refresh_preserves_failed_series_without_double_differencing(tmp_path, monkeypatch):
    from shared import fred
    specs = [fred.SeriesSpec('nfp', 'PAYEMS', 'last', '2026-01-01'),
             fred.SeriesSpec('unemployment', 'UNRATE', 'last', '2026-01-01')]
    dates = pd.date_range('2026-01-01', periods=3, freq='MS')
    pd.DataFrame({'nfp': [np.nan, 100., 100.], 'payems_level': [150000.,150100.,150200.],
                  'unemployment': [4., 4.1, 4.2]}, index=dates).rename_axis('date').to_csv(tmp_path/'labor_monthly.csv')
    monkeypatch.setattr(fred, 'DATA_PROC', tmp_path)
    monkeypatch.setattr(fred, 'collect_all_series', lambda systems: {'labor': specs})
    monkeypatch.setattr(fred, 'batch_fetch_raw', lambda specs: {'PAYEMS': pd.Series([150000.,150150.,150250.], index=dates)})
    frame = fred.fetch_for_systems(['labor'])['labor']
    assert frame.loc['2026-03-01', 'nfp'] == 100.
    assert frame.loc['2026-02-01', 'nfp'] == 150.
    assert frame.loc['2026-03-01', 'unemployment'] == 4.2
    assert frame.loc['2026-03-01', 'payems_level'] == 150250.


def test_production_refreshes_monthly_and_uses_repository_unique_cache_keys():
    root = Path(__file__).resolve().parents[2]
    daily = (root/'.github/workflows/daily.yml').read_text()
    assert 'run: python src/runner/refit.py\n' in daily
    assert 'run: python src/runner/refit.py --no-refresh' not in daily
    for path in (root/'.github/workflows').glob('*.yml'):
        for line in path.read_text().splitlines():
            if 'key: macro-data-' in line:
                assert '${{ github.run_id }}-${{ github.run_attempt }}' in line


def test_model_notice_is_not_labeled_as_data_freshness():
    from runner.email_render import render_dashboard
    html = render_dashboard({'gdp': {'warnings': ['gdp: HF adjustment reached its safety cap']}}, {}, '2026-09-10')
    assert 'Data and model notices' in html
    assert 'Data freshness' not in html
    assert 'safety cap' in html


def test_manual_production_validation_can_disable_email():
    import yaml
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root/'.github/workflows/daily.yml').read_text())
    assert workflow['env']['TZ'] == 'America/New_York'
    steps = workflow['jobs']['nowcast']['steps']
    send = next(s for s in steps if s['name'] == 'Send combined email')
    assert "github.event_name != 'workflow_dispatch' || inputs.send_email" in send['if']
    report = next(s for s in steps if s['name'] == 'Upload manual-run report for validation')
    assert "github.event_name == 'workflow_dispatch'" in report['if'] and report['continue-on-error'] is True
    # Reports quote Nasdaq consensus and the private global brief: private data repo, never a public artifact.
    assert '--repo "$PRIVATE_DATA_REPO"' in report['run'] and report['env']['GH_TOKEN'] == '${{ secrets.PRIVATE_DATA_TOKEN }}'
