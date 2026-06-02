"""Smoke test for the unified runner."""
from shared.paths import ROOT, SIGNALS_DIR


def test_signals_dir_exists():
    """Verify the signals directory path is configured."""
    assert SIGNALS_DIR == ROOT / "signals"


def test_runner_imports():
    """Verify runner modules can be imported."""
    from runner import daily, monthly
    assert hasattr(daily, "main")
    assert hasattr(monthly, "main")


def test_labor_interface_importable():
    """Verify labor interface can be imported."""
    from labor.interface import daily_nowcast, monthly_refit
    assert callable(daily_nowcast)
    assert callable(monthly_refit)


def test_inflation_interface_importable():
    """Verify inflation interface can be imported."""
    from inflation.interface import daily_nowcast, monthly_refit
    assert callable(daily_nowcast)
    assert callable(monthly_refit)
