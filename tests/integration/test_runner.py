"""Integration tests for the unified runner and system interfaces."""
import numpy as np

from shared.paths import ROOT, SIGNALS_DIR


def test_signals_dir_location():
    assert SIGNALS_DIR == ROOT / "signals"


def test_interfaces_expose_contract():
    """Every system exposes refit() + REFIT_CADENCE + daily_nowcast()
    (the GDP-ready cadence-tagged contract)."""
    import labor.interface as li
    import inflation.interface as ii
    for iface in (li, ii):
        assert callable(iface.refit)
        assert callable(iface.daily_nowcast)
        assert iface.REFIT_CADENCE in ("monthly", "quarterly")
    assert li.REFIT_CADENCE == "monthly"
    assert ii.REFIT_CADENCE == "monthly"


def _stub_results():
    return {
        "inflation": {
            "warnings": ["inflation: predictor X stale"],
            "text": "INFLATION BODY",
            "html": "<html><body><p>INFLATION HTML</p></body></html>",
            "headline": {
                "target_month": "2026-06",
                "headline": 2.96, "headline_ci": (2.5, 3.4),
                "core": 3.1, "core_ci": (2.7, 3.5),
                "calibrated": True,
                "threshold_probs": {"prob_gt_3.00": 0.42},
            },
        },
    }


def test_combined_report_degraded_mode():
    """A failed system produces an error banner, not a dead report."""
    from runner.report import build_text_report, build_html_report
    results = _stub_results()
    errors = {"labor": "Traceback ...\nRuntimeError: boom"}

    text = build_text_report(results, errors, "2026-06-11")
    assert "DEGRADED REPORT" in text
    assert "labor: RuntimeError: boom" in text
    assert "DATA FRESHNESS WARNINGS" in text
    assert "inflation: predictor X stale" in text
    assert "INFLATION BODY" in text          # surviving system still reported
    assert "2.96%" in text                   # summary headline + CI
    assert "[2.50% .. 3.40%]" in text
    assert "P(CPI > 3.0%):  42%" in text

    html = build_html_report(results, errors, "2026-06-11")
    assert "Degraded run" in html                 # unified dashboard banner
    assert "RuntimeError: boom" in html           # failed system surfaced
    assert "2.96%" in html                        # inflation headline tile
    assert "inflation: predictor X stale" in html # freshness surfaced
    assert "display:flex" not in html             # email-client-safe layout


def test_combined_report_healthy_two_systems():
    from runner.report import build_text_report
    results = _stub_results()
    results["labor"] = {
        "warnings": [],
        "text": "LABOR BODY",
        "html": "<html><body><p>LABOR HTML</p></body></html>",
        "headline": {
            "regime": "expansion", "regime_score": 0.10,
            "nfp_forecast": -12.0, "nfp_ci": (-237.0, 273.0),
            "claims_forecast": 212160.0, "claims_ci": (125343.0, 236905.0),
            "unemployment_forecast": 5.8, "unemployment_ci": (5.4, 6.0),
            "calibrated": True,
        },
    }
    text = build_text_report(results, {}, "2026-06-11")
    assert "DEGRADED" not in text
    assert "expansion" in text
    assert "-12K" in text and "[-237K .. +273K]" in text
    assert "LABOR BODY" in text and "INFLATION BODY" in text


def test_summary_handles_missing_values():
    from runner.report import build_text_report
    results = {"labor": {"warnings": [], "text": "x", "html": "<body>x</body>",
                         "headline": {"regime": "expansion",
                                      "regime_score": np.nan,
                                      "nfp_forecast": np.nan,
                                      "nfp_ci": (np.nan, np.nan)}}}
    text = build_text_report(results, {"inflation": "boom"}, "2026-06-11")
    assert "n/a" in text
    assert "UNAVAILABLE" in text
