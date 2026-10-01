"""#31: Kalman candidates replace the replayed Kalman forecast inside the ensemble."""
import pandas as pd
import pytest
from gdp.backtest.kalman_headline_effect import decide, headline_arms


def test_candidate_replaces_kalman_scaled_by_its_weight():
    q, d = pd.Timestamp('2024-01-01'), pd.Timestamp('2024-03-01')
    grid = pd.DataFrame([dict(quarter=q, ref_date=d, kalman=2.0, kalman_weight=.4, nowcast=3.0)])
    kalman = pd.DataFrame([dict(quarter='2024-Q1', ref_date=d, screen_horizon=45, actual_advance=2.5,
                                default=2.1, one_factor=1.0, default_mean4_25=2.3)])
    row = headline_arms(grid, kalman).iloc[0]
    assert row.current == 3.0
    assert row.default_refit == pytest.approx(3.0 + .4 * .1)
    assert row.one_factor == pytest.approx(3.0 + .4 * -1.0)
    assert row.blend25 == pytest.approx(3.0 + .4 * .3)


def test_missing_grid_date_fails_loudly():
    grid = pd.DataFrame([dict(quarter=pd.Timestamp('2024-01-01'), ref_date=pd.Timestamp('2024-03-02'),
                              kalman=2.0, kalman_weight=.4, nowcast=3.0)])
    kalman = pd.DataFrame([dict(quarter='2024-Q1', ref_date=pd.Timestamp('2024-03-01'), screen_horizon=45,
                                actual_advance=2.5, default=2.1, one_factor=1.0, default_mean4_25=2.3)])
    with pytest.raises(ValueError, match='replay grid'):
        headline_arms(grid, kalman)


def test_decision_needs_every_window():
    rows = []
    for window in ('all', 'excluding_shock', 'since2023'):
        for h in (45, 14):
            rows += [dict(window=window, horizon=h, arm='default_refit', mae=2.0),
                     dict(window=window, horizon=h, arm='one_factor', mae=1.9)]
    frame = pd.DataFrame(rows)
    assert decide(frame)['passes']
    frame.loc[(frame.window == 'all') & (frame.horizon == 14) & (frame.arm == 'one_factor'), 'mae'] = 2.1
    assert not decide(frame)['passes']
