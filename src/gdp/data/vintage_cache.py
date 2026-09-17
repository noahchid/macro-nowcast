"""GDP ALFRED cache backed by shared retrieval and provenance contracts."""
from pathlib import Path
from shared.paths import ROOT
from shared.vintage import PaginatedALFRED, read_cache, write_cache


def load_releases(series_id, cache_dir=None, *, refresh=False, fred=None):
    path=Path(cache_dir or ROOT/'data/processed/gdp_vintages')/f'{series_id}.csv'
    if path.exists() and not refresh:
        return read_cache(path,series_id)
    client=fred if fred is not None else PaginatedALFRED(observation_start='1776-07-04',realtime_start='1776-07-04')
    frame=client.get_series_all_releases(series_id)
    return write_cache(frame,path,series_id,getattr(client,'last_audit',{}))
