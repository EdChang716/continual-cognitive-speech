"""Resolve speech memory fractions from training windows, never test data."""
from copy import deepcopy
from decimal import Decimal, ROUND_CEILING


def fraction_capacity(fraction: float, count: int) -> int:
    if type(fraction) not in {int, float} or not 0 < fraction <= 1:
        raise ValueError("Memory fraction must be in (0, 1]")
    if type(count) is not int or count < 1:
        raise ValueError("Source training window count must be positive")
    return int((Decimal(str(fraction)) * count).to_integral_value(rounding=ROUND_CEILING))


def resolve_memory_capacity(config: dict, train: dict[str, list[dict]]) -> dict:
    """Return the actual capacity before run naming, cache lookup and training.

    The fixed capacity remains unchanged as the reservoir later admits current
    domain examples. The percentage specifies storage, not replay presentations,
    unique participants, or an assurance that all stored entries stay old-domain.
    A pre-resolved plan must match the actual (possibly smoke-limited) stream.
    """
    result = deepcopy(config)
    memory = result['memory']
    if 'capacity_fraction' not in memory:
        return result
    if result['phase'] != 'speech' or result['method'] in {'joint', 'separate'}:
        raise ValueError('Fractional memory applies only to sequential speech experiments')
    if memory.get('capacity_fraction_denominator') != 'source_training_windows':
        raise ValueError('Unsupported capacity fraction denominator')
    source = result['domains'][0]
    records = train[source]
    if any(row.get('split') != 'train' for row in records):
        raise ValueError('Memory budget may only use training records')
    count = len(records)
    capacity = fraction_capacity(memory['capacity_fraction'], count)
    if 'capacity_resolved_source_count' in memory:
        if memory['capacity_resolved_source_count'] != count or memory['capacity'] != capacity:
            raise ValueError('Resolved memory budget differs from the actual source training windows')
    memory['capacity'] = capacity
    memory['capacity_resolved_source_count'] = count
    return result
