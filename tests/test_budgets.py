from copy import deepcopy

import pytest

from ccspeech.training.budgets import fraction_capacity, resolve_memory_capacity
from ccspeech.training.config import base_config, validate_config


def configuration(fraction=.1):
    config = base_config('speech')
    config['memory'].update(capacity_fraction=fraction,
                            capacity_fraction_denominator='source_training_windows')
    return config


def test_published_source_window_budgets_and_exact_decimal_rounding():
    assert [fraction_capacity(f, 321) for f in (.05, .1, .15, .2)] == [17, 33, 49, 65]
    assert [fraction_capacity(f, 371) for f in (.05, .1, .15, .2)] == [19, 38, 56, 75]
    assert fraction_capacity(.07, 100) == 7


def test_resolve_depends_only_on_source_training_stream_and_is_immutable():
    config = configuration()
    original = deepcopy(config)
    train = {'en': [{'split': 'train'}] * 321, 'zh': [{'split': 'train'}] * 371}
    resolved = resolve_memory_capacity(config, train)
    assert config == original
    assert resolved['memory']['capacity'] == 33
    assert resolved['memory']['capacity_resolved_source_count'] == 321
    assert resolve_memory_capacity(resolved, train) == resolved
    config['domains'].reverse()
    assert resolve_memory_capacity(config, train)['memory']['capacity'] == 38


def test_stale_plan_denominator_or_capacity_is_rejected():
    config = configuration()
    config['memory'].update(capacity=33, capacity_resolved_source_count=321)
    with pytest.raises(ValueError, match='actual source'):
        resolve_memory_capacity(config, {'en': [{'split': 'train'}] * 320})
    config['memory']['capacity'] = 34
    with pytest.raises(ValueError, match='actual source'):
        resolve_memory_capacity(config, {'en': [{'split': 'train'}] * 321})
    with pytest.raises(ValueError, match='training records'):
        resolve_memory_capacity(configuration(), {'en': [{'split': 'test'}]})


@pytest.mark.parametrize('fraction', [0, -1, 1.1, True, float('nan'), float('inf')])
def test_invalid_fraction_rejected(fraction):
    with pytest.raises(ValueError):
        validate_config(configuration(fraction))
    with pytest.raises(ValueError):
        fraction_capacity(fraction, 20)


def test_fraction_requires_explicit_meaning_and_nonreference_speech():
    config = configuration()
    config['memory']['capacity_fraction_denominator'] = 'total_dataset'
    with pytest.raises(ValueError, match='denominator'):
        validate_config(config)
    config = configuration()
    config['method'] = 'joint'
    with pytest.raises(ValueError, match='sequential speech'):
        validate_config(config)


def test_smart_replay_validates_pool_size():
    config = configuration()
    config['method'] = 'smart_er'
    validate_config(config)
    config['memory']['smart_candidate_pool'] = 1
    with pytest.raises(ValueError, match='smart_candidate_pool'):
        validate_config(config)
