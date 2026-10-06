"""Government component in the first weeks of each quarter (daily-run warning).

Production targets the calendar quarter, so for roughly four weeks after each
quarter starts the federal-expenditure input (released with the previous
quarter's advance GDP) is unavailable and the primary government bridge emits no
forecast. Item 25's grid did not sample these dates. This replays item 25's
component candidates on weekly early-quarter dates from vintage inputs.
Research only: nothing is written outside the output folder.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from shared.paths import ROOT
from gdp.backtest.government_validation import component_metrics, screen
from gdp.data.vintage_inputs import GDPVintageInputs

OUTPUT = ROOT / 'results/backtest/government_validation/early_quarter'


def early_quarter_grid(start='2016-01-01', end='2026-04-01', weeks=4):
    """Weekly dates in the first `weeks` weeks of each quarter, targeting that quarter."""
    rows = []
    for quarter in pd.date_range(start, end, freq='QS'):
        for week in range(weeks):
            ref = quarter + pd.Timedelta(days=3 + 7 * week)
            rows.append({'quarter': f'{quarter.year}-Q{quarter.quarter}', 'ref_date': str(ref.date()),
                         'days_to_release': 1})   # all prerelease for the current quarter
    return pd.DataFrame(rows)


def run(output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provider = GDPVintageInputs()
    if provider.errors:
        raise ValueError(f'Unverified required vintage caches: {provider.errors}')
    rows = screen(provider, early_quarter_grid(), output)
    return rows


if __name__ == '__main__':
    rows = run()
    summary = component_metrics(rows)
    print(summary[(summary.window.isin(['all', 'since2023', '2020'])) & (summary.scope == 'available')]
          .pivot_table(index='window', columns='policy', values='mae').round(3).to_string())
    primary = rows[rows.policy == 'primary']
    print('primary missing on', int(primary.forecast.isna().sum()), 'of', len(primary), 'early-quarter dates')
