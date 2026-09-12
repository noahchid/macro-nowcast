import numpy as np
import pytest
from gdp.daily_update import select_interval


@pytest.mark.parametrize('candidate', [(np.nan, 2.), (-1., np.inf), (2., -1.), None, (1.,)])
def test_invalid_calibration_cannot_overwrite_valid_fallback(candidate):
    assert select_interval((-2., 3.), candidate) == ((-2., 3.), False)


def test_valid_interval_preserves_bias_and_can_replace_missing_bootstrap():
    assert select_interval((np.nan, np.nan), (2., 4.)) == ((2., 4.), True)
    assert select_interval((-2., 3.), (1., 1.)) == ((1., 1.), True)
