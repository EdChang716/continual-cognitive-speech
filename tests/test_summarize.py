"""Architecture and adapter factors stay visible and scientifically separate."""
import csv
import json

import pytest

from ccspeech.evaluation.summarize import report_model_metadata, summarize
from ccspeech.training.config import base_config


@pytest.mark.parametrize('architecture,policy,scope,expected', [
    (None, 'full', None, ('encoder_classifier', 'not_applicable')),
    (None, 'lora_classifier', None, ('encoder_classifier', 'encoder')),
    ('mcivoice_caf', 'classifier_only', None, ('mcivoice_caf', 'not_applicable')),
    ('mcivoice_caf', 'encoder_lora_only', None, ('mcivoice_caf', 'encoder')),
    ('mcivoice_caf', 'lora_classifier', None, ('mcivoice_caf', 'both')),
    ('mcivoice_caf', 'lora_classifier', 'encoder', ('mcivoice_caf', 'encoder')),
    ('mcivoice_caf', 'lora_classifier', 'decoder', ('mcivoice_caf', 'decoder')),
    ('mcivoice_caf', 'lora_classifier', 'decoder_cross_attention', ('mcivoice_caf', 'decoder_cross_attention')),
])
def test_effective_model_metadata(architecture, policy, scope, expected):
    config = base_config('speech')
    config['updates']['policy'] = policy
    if architecture is not None:
        config['model']['architecture'] = architecture
    if scope is not None:
        config['updates']['scope'] = scope
    assert report_model_metadata(config) == dict(zip(('architecture', 'adapter_scope'), expected))


def test_summary_preserves_architecture_and_scope_in_per_run_and_seed_tables(tmp_path):
    variants = [(None, None), ('mcivoice_caf', 'both'), ('mcivoice_caf', 'encoder'),
                ('mcivoice_caf', 'decoder')]
    for index, (architecture, scope) in enumerate(variants):
        for seed in (42, 43, 44):
            config = base_config('speech')
            config['seed'] = seed
            config['updates']['policy'] = 'lora_classifier'
            if architecture:
                config['model']['architecture'] = architecture
            if scope:
                config['updates']['scope'] = scope
            final = {'selection_score': .5, 'domains': {
                domain: {'metrics': {'accuracy': .5, 'macro_f1': .5, 'balanced_accuracy': .5,
                                      'auroc': .5, 'n': 10}, 'cost': {}}
                for domain in ('en', 'zh')}}
            directory = tmp_path / f'variant{index}-seed{seed}'
            directory.mkdir()
            (directory / 'result.json').write_text(json.dumps({
                'config': config, 'validation': {'final': final}, 'wall_seconds': 1.}))
    output = tmp_path / 'summary.csv'
    result = summarize(tmp_path, output)
    assert result['runs'] == 12 and result['groups'] == 4
    expected = {('encoder_classifier', 'encoder'), ('mcivoice_caf', 'both'),
                ('mcivoice_caf', 'encoder'), ('mcivoice_caf', 'decoder')}
    for path in (output, tmp_path / 'summary_seeds.csv'):
        with path.open() as source:
            rows = list(csv.DictReader(source))
        assert {(row['architecture'], row['adapter_scope']) for row in rows} == expected
        if path != output:
            assert all(row['complete_seeds_42_43_44'] == 'True' for row in rows)
