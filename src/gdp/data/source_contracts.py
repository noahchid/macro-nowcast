"""Explicit migration of GDP's historical misnamed source columns.

These are identity corrections, not substitutions of economic series. Never
expose both names to a factor model: duplicate predictors change its weighting.
"""
from __future__ import annotations

import pandas as pd

SOURCE_CONTRACT_VERSION = 2
ALIASES = {
    'mfg_inventories': 'mfg_sales',             # MNFCTRSMSA
    'cap_goods_shipments': 'core_capital_goods_orders',  # NEWORDER
    'ism_manufacturing': 'mfg_employment',     # MANEMP
}
SUFFIXES = ('', '_mom', '_yoy', '_qoq', '_saar')


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Migrate known cache names without changing values or duplicating inputs.

    Coexisting columns must agree wherever both are observed. Fill only missing
    cells from the equivalent legacy series; reject conflicting identities.
    """
    out = frame.copy()
    for old, new in ALIASES.items():
        for suffix in SUFFIXES:
            legacy, canonical = old + suffix, new + suffix
            if legacy not in out:
                continue
            if canonical in out:
                overlap = out[legacy].notna() & out[canonical].notna()
                if not out.loc[overlap, legacy].eq(out.loc[overlap, canonical]).all():
                    raise ValueError(f'Conflicting GDP source aliases: {legacy}, {canonical}')
                out[canonical] = out[canonical].combine_first(out[legacy])
                out = out.drop(columns=legacy)
            else:
                out = out.rename(columns={legacy: canonical})
    return out


def require_current_source_contract(config: dict):
    """Old coefficients must not silently consume renamed/frequency-changed data."""
    if config.get('meta', {}).get('source_contract_version') != SOURCE_CONTRACT_VERSION:
        raise ValueError('GDP source contract changed; run the quarterly refit before daily inference')
