"""P4 changes inference only, retaining frozen global checkpoints and test gates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from ccspeech.evaluation.local_extension import evaluate_local_extension
from ccspeech.training.engine import final_test, run_experiment
from test_engine import prepared, offline_whisper_tokenizer, _mcivoice_config, _assert_tree


@pytest.fixture
def global_run(prepared, tmp_path, offline_whisper_tokenizer):
    root, configure = prepared
    config = _mcivoice_config(configure, 'derpp')
    config['memory'].update(capacity_fraction=.1, capacity_fraction_denominator='source_training_windows')
    config['updates'].update(policy='lora_classifier', scope='both', rank=2, alpha=4,
                              dropout=.1, placement='all')
    return root, run_experiment(config, output_root=tmp_path / 'runs')


def _json(path):
    return json.loads(path.read_text())


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_same_checkpoints_all_three_inference_views_restore_live_and_saved_state(global_run, tmp_path, monkeypatch):
    root, run = global_run
    originals = {path: _hash(path) for path in (tmp_path / 'runs').rglob('*') if path.is_file()}
    from ccspeech.training import prediction, loop
    evaluate = prediction.evaluate_domains
    calls = []

    def checked(model, retrieval, collator, records, memory, config, **kwargs):
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        memory_before = deepcopy(memory.state_dict())
        rng_before = torch.get_rng_state().clone()
        result = evaluate(model, retrieval, collator, records, memory, config, **kwargs)
        _assert_tree(before, model.state_dict())
        _assert_tree(memory_before, memory.state_dict())
        assert torch.equal(rng_before, torch.get_rng_state())
        calls.append(kwargs['method'])
        return result

    monkeypatch.setattr(prediction, 'evaluate_domains', checked)
    monkeypatch.setattr(loop, 'train_stage', lambda *a, **kw: pytest.fail('P4 performed global training'))
    original_open = Path.open
    forbidden = {root / 'locked/taukadial/test_labels.csv', root / 'processed/speech_v2/test.csv'}

    def guarded(path, *args, **kwargs):
        if path in forbidden:
            pytest.fail('Validation extension opened test records/diagnoses')
        return original_open(path, *args, **kwargs)

    torch_rng = torch.get_rng_state().clone()
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', guarded)
        path = evaluate_local_extension(run, output_root=tmp_path / 'extensions', allow_smoke=True)
    assert torch.equal(torch_rng, torch.get_rng_state())
    document = _json(path)
    assert calls == ['er', 'mbpa', 'mbpa_random'] * 2
    assert document['completed'] is True and document['pilot'] is False
    assert document['global_training_performed'] is document['new_checkpoint_selection'] is False
    assert document['contract']['local_adaptation']['steps'] == 1
    assert document['contract']['prediction_precision'] == 'float32'
    assert set(document['reports']) == {'direct', 'nearest_local', 'random_local'}
    for variant, reports in document['reports'].items():
        for stage in ('source', 'final'):
            assert set(reports[stage]['domains']) == {'en', 'zh'}
            for domain in ('en', 'zh'):
                item = reports[stage]['domains'][domain]
                assert item['metrics']['n'] == 2
                assert item['cost']['adapted_queries'] == (0 if variant == 'direct' else 2)
                assert (path.parent / variant / stage / f'{domain}_participants.csv').is_file()
    parent = _json(run / 'result.json')
    for stage in ('source', 'final'):
        assert document['reports']['direct'][stage]['selection_score'] == parent['validation'][stage]['selection_score']
    assert all(_hash(path) == value for path, value in originals.items())
    with pytest.raises(FileExistsError, match='immutable'):
        evaluate_local_extension(run, output_root=tmp_path / 'extensions', allow_smoke=True)


def test_test_extension_requires_parent_test_and_full_matching_validation(global_run, tmp_path):
    _, run = global_run
    kwargs = {'output_root': tmp_path / 'extensions', 'allow_smoke': True}
    with pytest.raises(ValueError, match='Parent final-test'):
        evaluate_local_extension(run, split='test', **kwargs)
    validation_path = evaluate_local_extension(run, **kwargs)
    final_test(run, allow_smoke=True)
    with pytest.raises(ValueError, match='full validation extension'):
        evaluate_local_extension(run, output_root=tmp_path / 'missing-validation', split='test', allow_smoke=True)
    test_path = evaluate_local_extension(run, split='test', **kwargs)
    report = _json(test_path)
    assert report['parent_test_sha256'] == _hash(run / 'test.json')
    assert report['contract'] == _json(validation_path)['contract']
    assert report['test_data_fingerprint'] == _json(run / 'test.json')['test_data_fingerprint']
    with pytest.raises(ValueError, match='full validation extension'):
        evaluate_local_extension(run, split='test', steps=2, **kwargs)


@pytest.mark.parametrize('pilot_participants', [None, 1])
def test_new_validation_protocol_cannot_be_created_after_parent_test(
        global_run, tmp_path, monkeypatch, pilot_participants):
    _, run = global_run
    final_test(run, allow_smoke=True)
    original = Path.read_text

    def guarded(path, *args, **kwargs):
        if path.name == 'test.json':
            pytest.fail('Validation gate must inspect existence without reading test outcomes')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', guarded)
    with pytest.raises(ValueError, match='before the parent final-test'):
        evaluate_local_extension(run, output_root=tmp_path / 'extensions',
                                 pilot_participants=pilot_participants, allow_smoke=True)


def test_pilot_is_label_blind_distinct_and_cannot_authorize_test(global_run, tmp_path):
    _, run = global_run
    kwargs = {'output_root': tmp_path / 'extensions', 'allow_smoke': True}
    pilot = _json(evaluate_local_extension(run, pilot_participants=1, **kwargs))
    assert pilot['pilot'] is True
    assert pilot['records'] == {d: {'windows': 1, 'participants': 1} for d in ('en', 'zh')}
    assert pilot['full_split_window_counts'] == {'en': 2, 'zh': 2}
    assert pilot['contract']['local_adaptation']['neighbors'] == 2
    assert pilot['contract']['local_adaptation']['steps'] == 1
    final_test(run, allow_smoke=True)
    with pytest.raises(ValueError, match='full validation extension'):
        evaluate_local_extension(run, split='test', **kwargs)
    with pytest.raises(ValueError, match='Timing pilots require validation'):
        evaluate_local_extension(run, split='test', pilot_participants=1, **kwargs)


def test_invalid_protocol_and_changed_data_are_rejected(global_run, tmp_path):
    root, run = global_run
    with pytest.raises(ValueError, match='Smoke runs'):
        evaluate_local_extension(run, output_root=tmp_path / 'extensions')
    for value in (0, -1, True):
        with pytest.raises(ValueError):
            evaluate_local_extension(run, output_root=tmp_path / 'extensions', steps=value, allow_smoke=True)
    with pytest.raises(ValueError, match='outside parent'):
        evaluate_local_extension(run, output_root=run / 'extension', allow_smoke=True)
    path = root / 'processed/speech_v2/validation.csv'
    path.write_text(path.read_text().replace('synthetic example', 'modified transcript'))
    with pytest.raises(ValueError, match='data differs'):
        evaluate_local_extension(run, output_root=tmp_path / 'extensions', allow_smoke=True)


def test_parent_test_fingerprint_tampering_is_rejected(global_run, tmp_path):
    _, run = global_run
    kwargs = {'output_root': tmp_path / 'extensions', 'allow_smoke': True}
    evaluate_local_extension(run, **kwargs)
    final_test(run, allow_smoke=True)
    path = run / 'test.json'
    report = _json(path)
    report['test_data_fingerprint']['locked/taukadial/test_labels.csv'] = 'changed'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='Test data differs'):
        evaluate_local_extension(run, split='test', **kwargs)
