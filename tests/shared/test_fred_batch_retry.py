"""Transient FRED errors are retried; persistent ones are reported with their type."""
import pandas as pd
from shared import fred
from shared.fred import SeriesSpec


class Flaky:
    def __init__(self, failures):
        self.failures, self.calls = dict(failures), []
    def get_series(self, sid, observation_start=None):
        self.calls.append(sid)
        if self.failures.get(sid, 0) > 0:
            self.failures[sid] -= 1
            raise ValueError(None)
        return pd.Series([1.0], index=pd.to_datetime(['2026-08-01']))


def test_transient_failure_is_retried(monkeypatch, capsys):
    monkeypatch.setattr(fred.time, 'sleep', lambda s: None)
    client = Flaky({'BOPGSTB': 2})
    raw = fred.batch_fetch_raw({'gdp': [SeriesSpec('trade_balance', 'BOPGSTB', 'last', '2005-01-01')]}, client=client)
    assert 'BOPGSTB' in raw and client.calls.count('BOPGSTB') == 3


def test_persistent_failure_is_reported_with_type(monkeypatch, capsys):
    monkeypatch.setattr(fred.time, 'sleep', lambda s: None)
    raw = fred.batch_fetch_raw({'gdp': [SeriesSpec('trade_balance', 'BOPGSTB', 'last', '2005-01-01')]}, client=Flaky({'BOPGSTB': 9}))
    assert 'BOPGSTB' not in raw
    assert "ValueError(None)" in capsys.readouterr().out
