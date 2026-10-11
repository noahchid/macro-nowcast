"""Tests see the frozen seed CPI/PCE calendar, never the live committed state.

Daily runs commit `data/processed/inflation_release_calendar.json`, whose future
events follow BLS/BEA (e.g. the September 2026 CPI release was dropped when BLS
removed it from its schedule). Tests must not change with that file.
"""
import json
import pytest


@pytest.fixture(autouse=True)
def frozen_release_calendar():
    from inflation.data.calendar import install_calendar_state
    from inflation.data.release_calendar import SEED
    install_calendar_state(json.loads(SEED.read_text()))
    yield
    install_calendar_state(json.loads(SEED.read_text()))
