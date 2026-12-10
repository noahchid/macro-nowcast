from types import SimpleNamespace

import pandas as pd
import pytest

from desk.cpi_nowcast import mom_from_yoy, release_nowcast, release_signals

PATH = {'2026-11': {'headline': 3.5, 'core': 2.8, 'items': {'shelter': 4.0}},
        '2026-12': {'headline': 9.0, 'core': 9.0, 'items': {}}}
LEVELS = {'CPIAUCSL': {'2025-11-01': 100.0, '2026-10-01': 103.0},
          'CPILFESL': {'2025-11-01': 200.0, '2026-10-01': 204.0}}


def result(month='2026-11', path=PATH):
    return SimpleNamespace(next_unpublished_month=pd.Timestamp(month + '-01') if month else None,
                           forecast_path=path, target_month=pd.Timestamp('2026-12-01'))


def test_mom_from_yoy_matches_index_arithmetic():
    assert mom_from_yoy(3.5, 100.0, 103.0) == pytest.approx((103.5 / 103 - 1) * 100)


def test_release_nowcast_uses_next_unpublished_month_not_target():
    out = release_nowcast(result(), LEVELS)
    assert out['reference'] == '2026-11'
    assert (out['headline_yoy'], out['core_yoy'], out['items_yoy']) == (3.5, 2.8, {'shelter': 4.0})
    assert out['headline_mom'] == pytest.approx((103.5 / 103 - 1) * 100)
    assert out['core_mom'] == pytest.approx((1.028 * 200 / 204 - 1) * 100)


def test_release_nowcast_missing_level_gives_none_mom():
    out = release_nowcast(result(), {'CPIAUCSL': {'2026-10-01': 103.0}})
    assert out['headline_mom'] is None and out['core_mom'] is None
    assert out['headline_yoy'] == 3.5
    assert [s['system'] for s in release_signals(out)] == []


def test_release_nowcast_none_without_month_or_entry():
    assert release_nowcast(result(month=None), LEVELS) is None
    assert release_nowcast(result(path={}), LEVELS) is None


def test_release_signals_shape_skips_none():
    out = release_nowcast(result(), {'CPIAUCSL': LEVELS['CPIAUCSL']})
    sigs = release_signals(out)
    assert [(s['system'], s['target_period']) for s in sigs] == [('cpi_headline_mom', '2026-11')]
    assert sigs[0]['point_estimate'] == pytest.approx(out['headline_mom'])
