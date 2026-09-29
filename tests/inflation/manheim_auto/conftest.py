"""Fail any Manheim test that writes to the tracked data files (#46)."""
import hashlib
import pytest
from shared.paths import ROOT

TRACKED = ROOT / 'data' / 'external' / 'manheim_monthly_appends.csv'


def _digest():
    return hashlib.sha256(TRACKED.read_bytes()).hexdigest() if TRACKED.exists() else None


@pytest.fixture(autouse=True)
def tracked_data_untouched():
    before = _digest()
    yield
    assert _digest() == before, 'test modified data/external/manheim_monthly_appends.csv'
