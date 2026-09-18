"""Explicit CPI accounting partitions with independently observed parent indexes.

These fixed-weight YoY identities are model approximations, not an exact
reproduction of BLS index aggregation or historical expenditure weights.
"""
from collections import Counter
import math

import pandas as pd

from inflation.models.model_registry import build_item_configs


def validate_partitions(config):
    items = build_item_configs(config)
    partitions = config['partitions']
    visited, leaves = set(), []

    def walk(name, ancestors):
        if name in ancestors:
            raise ValueError('Cyclic CPI partition')
        if name in items:
            leaves.append(name)
            return items[name].weight
        if name not in partitions:
            raise ValueError(f'Unknown CPI partition child: {name}')
        if name in visited:
            raise ValueError(f'Overlapping CPI partition: {name}')
        visited.add(name)
        spec = partitions[name]
        weight = float(spec['weight'])
        if not spec.get('parent_col') or not spec.get('children'):
            raise ValueError('CPI partition requires parent and children')
        total = sum(walk(child, ancestors | {name}) for child in spec['children'])
        if not math.isfinite(weight) or weight <= 0 or not math.isclose(total, weight, abs_tol=1e-10):
            raise ValueError(f'CPI partition weights do not reconcile: {name}')
        residual = spec.get('residual')
        if residual and (residual not in spec['children'] or residual not in items
                         or items[residual].fred_id != 'residual'):
            raise ValueError(f'Invalid CPI residual: {name}')
        return weight

    if not math.isclose(walk('headline', set()), 1., abs_tol=1e-10):
        raise ValueError('Headline CPI partition must total one')
    if set(leaves) != set(items) or any(n != 1 for n in Counter(leaves).values()):
        raise ValueError('CPI items must appear exactly once')
    if visited != set(partitions):
        raise ValueError('Unreachable CPI partitions')
    residuals = [p['residual'] for p in partitions.values() if p.get('residual')]
    if set(residuals) != {key for key, item in items.items() if item.fred_id == 'residual'}:
        raise ValueError('Every residual requires one explicit partition')
    direct = [item.fred_id for item in items.values() if item.fred_id != 'residual']
    if len(direct) != len(set(direct)):
        raise ValueError('Duplicate direct CPI series')
    for item in items.values():
        if not math.isfinite(item.weight) or item.weight <= 0:
            raise ValueError('CPI item weights must be positive')
    return items


def compute_partition_residuals(frame, config):
    """Recompute all residual rows; missing required anchors stay missing."""
    items = validate_partitions(config)
    partitions = config['partitions']
    out = frame.copy()

    def series(column):
        return out[column] if column in out else pd.Series(float('nan'), index=out.index)

    for spec in partitions.values():
        residual = spec.get('residual')
        if not residual:
            continue
        value = spec['weight'] * series(spec['parent_col'])
        for child in spec['children']:
            if child == residual:
                continue
            if child in partitions:
                node = partitions[child]
                value = value - node['weight'] * series(node['parent_col'])
            else:
                value = value - items[child].weight * series(items[child].target_col)
        out[items[residual].target_col] = value / items[residual].weight
    return out
