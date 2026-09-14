import numpy as np
import pytest
from gdp.backtest.alignment_regression_diagnosis import combine


def test_counterfactual_preserves_archived_pre16_missing_kalman_branch():
    weights={'bridge_weight':.2,'factor_weight':.3,'kalman_weight':.5}
    assert combine({'bridge':2.,'factor':4.,'kalman':np.nan},weights)==pytest.approx(1.6)
    assert combine({'bridge':2.,'factor':4.,'kalman':6.},weights)==pytest.approx(4.6)


def test_three_model_branch_renormalizes_when_bridge_unavailable():
    weights={'bridge_weight':.2,'factor_weight':.3,'kalman_weight':.5}
    assert combine({'bridge':np.nan,'factor':4.,'kalman':6.},weights)==pytest.approx(5.25)
