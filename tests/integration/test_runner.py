"""Smoke test for the unified runner."""
import numpy as np
import pandas as pd
import pytest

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


def test_inflation_interface_refits_and_can_nowcast(monkeypatch):
    """Exercise the real inflation model/aggregator/engine API contract."""
    from inflation import interface
    from inflation.models import model_registry

    config = {
        "meta": {"train_end": "2026-06-01"},
        "items": {
            "test_item": {
                "label": "Test Item",
                "fred_id": "TEST",
                "weight": 1.0,
                "group": "shelter",
                "target_col": "test_yoy",
                "model": {
                    "type": "ar1_only",
                    "predictors": [],
                    "fallback": "ar1",
                },
            }
        },
        "groups": {"shelter": ["test_item"]},
    }
    monkeypatch.setattr(model_registry, "load_config", lambda path=None: config)

    index = pd.date_range("2021-01-01", "2026-07-01", freq="MS")
    macro = pd.DataFrame(
        {"test_yoy": 2.0 + np.sin(np.arange(len(index)) / 6)},
        index=index,
    )

    bundle = interface.monthly_refit(macro)

    assert bundle["items"]["test_item"].model is not None
    assert not bundle["forecast"].empty

    signals = interface.daily_nowcast(
        macro,
        pd.DataFrame(),
        pd.Timestamp("2026-08-01"),
        model_bundle=bundle,
    )
    assert [signal.system for signal in signals] == [
        "inflation_headline",
        "inflation_core",
    ]
    assert all(np.isfinite(signal.point_estimate) for signal in signals)


def test_monthly_runner_enriches_and_persists_inflation_frame(
    monkeypatch, tmp_path
):
    from inflation import interface
    from inflation.data import external_loaders, fred_fetcher
    from runner import monthly

    base = pd.DataFrame(
        {"cpi_yoy": [3.0]},
        index=pd.DatetimeIndex(["2026-07-01"], name="date"),
    )
    enriched = base.assign(manheim_yoy=1.5)
    seen = {}

    monkeypatch.setattr(monthly, "DATA_PROC", tmp_path)
    monkeypatch.setattr(fred_fetcher, "fetch_all", lambda: base)

    def fake_external(frame):
        seen["external_input"] = frame
        return enriched

    def fake_save(frame, path):
        seen["saved_frame"] = frame
        seen["saved_path"] = path
        return path

    def fake_refit(frame):
        seen["refit_frame"] = frame
        return {"items": {}}

    monkeypatch.setattr(external_loaders, "load_all_external", fake_external)
    monkeypatch.setattr(fred_fetcher, "save_macro", fake_save)
    monkeypatch.setattr(interface, "monthly_refit", fake_refit)
    monkeypatch.setattr(monthly, "save_models", lambda bundle, path: None)

    monthly._run_inflation_refit(fetch=True)

    assert seen["external_input"] is base
    assert seen["saved_frame"] is enriched
    assert seen["refit_frame"] is enriched
    assert seen["saved_path"] == tmp_path / "inflation_monthly.csv"


def test_monthly_runner_exits_nonzero_when_a_component_fails(monkeypatch):
    from runner import monthly

    def fail_labor(fetch):
        raise ValueError("broken labor refit")

    monkeypatch.setattr(monthly, "_run_labor_refit", fail_labor)
    monkeypatch.setattr(monthly, "_run_inflation_refit", lambda fetch: None)

    with pytest.raises(RuntimeError, match="Monthly refit failed for: labor"):
        monthly.main(fetch=False, run_date="2026-08-01")


def test_monthly_workflow_does_not_git_add_cached_data():
    workflow = (ROOT / ".github" / "workflows" / "monthly.yml").read_text()
    assert "path: data/processed" in workflow
    assert "git add signals/ data/processed/" not in workflow
