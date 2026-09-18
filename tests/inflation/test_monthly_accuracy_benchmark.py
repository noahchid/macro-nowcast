import numpy as np
import pandas as pd

from inflation.monthly_update import compute_oos_accuracy


class StubModel:
    def __init__(self, fitted):
        self.fitted_values = fitted


class StubAggregator:
    def headline(self, item_forecasts):
        values = [v for v in item_forecasts.values() if np.isfinite(v)]
        return float(np.mean(values)) if values else np.nan


def test_monthly_accuracy_benchmarks_against_one_month_persistence():
    index = pd.date_range("2022-01-01", periods=30, freq="MS")
    actual = pd.Series(3.0 + 0.05 * np.arange(30), index=index, name="cpi_yoy")
    macro = pd.DataFrame({"cpi_yoy": actual,
                          "core_cpi_yoy": actual - 0.5,
                          "exp_cleveland_1y": actual + 2.0})
    # A perfect one-month-ahead model: fitted value equals the realized print.
    models = {"items": {"only": StubModel(actual)}, "aggregator": StubAggregator(),
              "train_end": "2022-12-01"}
    accuracy = compute_oos_accuracy(macro, models)
    assert accuracy["model_mae"] == 0.0
    assert np.isclose(accuracy["baseline_mae"], 0.05)          # persistence misses one step
    assert accuracy["beat_rate"] == 1.0
    assert np.isclose(accuracy["net_edge"], 0.05)
    assert "persistence" in accuracy["baseline_name"]
    assert "clev_mae" not in accuracy
