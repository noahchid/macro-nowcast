# tests/used_mv_v2/test_manheim_staleness.py
import pandas as pd
from inflation.data.external_loaders import manheim_staleness


def test_fresh():
    age, stale = manheim_staleness(pd.Timestamp("2026-04-01"),
                                   run_date=pd.Timestamp("2026-05-20"))
    assert age == 1 and stale is False


def test_stale_beyond_threshold():
    age, stale = manheim_staleness(pd.Timestamp("2025-12-01"),
                                   run_date=pd.Timestamp("2026-05-20"))
    assert age == 5 and stale is True


def test_boundary_two_months_not_stale():
    age, stale = manheim_staleness(pd.Timestamp("2026-03-01"),
                                   run_date=pd.Timestamp("2026-05-20"))
    assert age == 2 and stale is False  # threshold is >2
