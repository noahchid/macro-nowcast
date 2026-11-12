"""Interval verdicts: coverage below target means intervals are too narrow."""
import pandas as pd
import pytest

from inflation.backtest.walk_forward import format_backtest_report


@pytest.mark.parametrize('coverage, verdict', [
    (0.70, 'OVERCONFIDENT (intervals too narrow)'),
    (0.99, 'UNDERCONFIDENT (intervals too wide)'),
    (0.91, 'WELL CALIBRATED'),
])
def test_coverage_verdict_direction(coverage, verdict):
    report = format_backtest_report(pd.DataFrame({'horizon': [1], 'n_fallback': [0]}),
                                    {'1M_coverage': coverage, '1M_coverage_n': 40})
    assert f'Assessment:         {verdict}' in report
