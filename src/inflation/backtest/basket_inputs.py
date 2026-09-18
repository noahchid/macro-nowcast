"""Fetch only new CPI partition reference series into isolated research files."""
import hashlib
import json
import os
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

from shared.paths import ROOT

SERIES = {'cpi_core_goods': 'CUSR0000SACL1E', 'cpi_core_services': 'CUSR0000SASLE',
          'cpi_apparel_total': 'CPIAPPSL', 'cpi_tuition': 'CUSR0000SEEB'}


def fetch():
    load_dotenv(ROOT/'.env')
    fred = Fred(api_key=os.getenv('FRED_API_KEY'))
    data, metadata = {}, []
    for column, sid in SERIES.items():
        info = fred.get_series_info(sid)
        series = fred.get_series(sid, observation_start='2010-01-01')
        if info.frequency != 'Monthly' or info.seasonal_adjustment != 'Seasonally Adjusted':
            raise ValueError(f'Unexpected CPI source frequency/adjustment: {sid}')
        if series.dropna().empty or not series.index.is_unique:
            raise ValueError(f'Invalid CPI source observations: {sid}')
        data[column] = series
        metadata.append(dict(column=column, series_id=sid, title=info.title,
                             seasonal_adjustment=info.seasonal_adjustment, frequency=info.frequency,
                             url=f'https://fred.stlouisfed.org/series/{sid}',
                             first_observation=str(series.index.min().date()),
                             last_observation=str(series.index.max().date())))
    output = ROOT/'results/backtest/inflation_basket_v1'
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(data)
    frame.index.name = 'date'
    path = output/'supplemental_levels.csv'
    frame.to_csv(path)
    receipt = {'retrieved_at': datetime.now(timezone.utc).isoformat(),
               'source': 'FRED latest revised observations, not ALFRED vintages',
               'series': metadata, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (output/'supplemental_manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    fetch()
