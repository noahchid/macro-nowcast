"""Read-only inventory of vintage cache receipts; never certifies legacy bytes."""
import json
from pathlib import Path
import pandas as pd
from shared.paths import ROOT
from shared.vintage import cache_receipt


def audit():
    folders=['data/processed/fed_vintages','data/processed/gdp_vintages',
             'results/backtest/gdp_vintages/input_cache','results/backtest/claims_causal/input_cache']
    rows=[]
    for folder in folders:
        for path in sorted((ROOT/folder).glob('*')):
            if path.suffix not in ('.csv','.parquet'):continue
            row={'path':str(path.relative_to(ROOT))}
            try:
                receipt=cache_receipt(path)
                row.update(status=receipt['status'],pagination_complete=receipt.get('pagination_complete',False),
                           missing_values_preserved=receipt.get('missing_values_preserved',False),
                           requested_observation_start=receipt.get('observation_start'),requested_realtime_end=receipt.get('realtime_end'))
                frame=pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path)
                row.update(rows=len(frame),first_reference=str(pd.to_datetime(frame.date).min().date()),
                           last_reference=str(pd.to_datetime(frame.date).max().date()),
                           last_release=str(pd.to_datetime(frame.realtime_start).max().date()))
            except Exception as exc:
                row.update(status='invalid',reason=type(exc).__name__)
            rows.append(row)
    return rows


if __name__=='__main__':
    rows=audit();output=ROOT/'results/backtest/vintage_contract_audit';output.mkdir(parents=True,exist_ok=True)
    (output/'inventory.json').write_text(json.dumps({'caches':rows,'counts':pd.Series([r['status'] for r in rows]).value_counts().to_dict(),
        'scope':'Read-only local receipts. Verified means bounded retrieval and bytes, not independent publisher completeness or latest freshness.'},indent=2))
    print(pd.Series([r['status'] for r in rows]).value_counts().to_string())
