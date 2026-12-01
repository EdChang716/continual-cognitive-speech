"""Isolated TRAIN-only small-panel learning diagnostic; never a campaign fit.

The gate measures memorization of a balanced sixteen-person TRAIN panel. It
does not validate clinical utility or choose a research learning rate. Two
explicit conditions share model initialization and dropout RNG: the reference
initial LR/loss, and a higher-LR unweighted capacity stress. Neither condition
reproduces the complete epoch schedule or population of the historical fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from ccspeech.evaluation.metrics import classification_metrics
from ccspeech.methods.optim import TimescaleOptimizer
from ccspeech.models import build_model, configure_updates, parameter_groups
from .config import canonical_hash
from .data import load_records, make_collator
from .paper_baselines import PROTOCOL_ID, engine_config
from .state import atomic_checkpoint, atomic_json, rng_state, restore_rng, seed_everything
from .supervised_loss import SupervisedLoss, resolve_loss_metadata
from .v2_protocol import resolved_identity, source_job


def select_panel(records: list[dict], *, seed: int = 31, per_class: int = 8) -> list[dict]:
    """Select one window per distinct person, independently of model outputs."""
    if type(seed) is not int or type(per_class) is not int or per_class < 1:
        raise ValueError('Seed and per_class must be integers; per_class must be positive')
    people, ids = {}, set()
    for row in records:
        if row.get('split') != 'train' or row.get('domain') != 'en':
            raise ValueError('Diagnostic accepts English TRAIN records only')
        if type(row.get('label')) is not int or row['label'] not in (0, 1):
            raise ValueError('Diagnostic requires binary TRAIN labels')
        person, identifier = str(row.get('participant_id', '')), str(row.get('example_id', ''))
        if not person or not identifier or identifier in ids:
            raise ValueError('Missing participant/example identity or duplicate example')
        ids.add(identifier)
        group = people.setdefault(person, [])
        if group and group[0]['label'] != row['label']:
            raise ValueError('Conflicting participant labels')
        group.append(row)
    def rank(value):
        return hashlib.sha256(f'{seed}:{value}'.encode()).hexdigest(), value
    result = []
    for label in (0, 1):
        candidates = sorted((person for person, rows in people.items() if rows[0]['label'] == label), key=rank)
        if len(candidates) < per_class:
            raise ValueError('Too few distinct TRAIN participants for balanced panel')
        for person in candidates[:per_class]:
            result.append(min(people[person], key=lambda row: rank(row['example_id'])))
    return sorted(result, key=lambda row: rank(row['example_id']))


def learning_gate(metrics: dict) -> bool:
    return (metrics['n'] == 16 and metrics['label_counts'] == {'0': 8, '1': 8}
            and all(math.isfinite(metrics[key]) for key in ('accuracy', 'f1_hc', 'f1_mci'))
            and metrics['accuracy'] >= .95 and metrics['f1_hc'] >= .9 and metrics['f1_mci'] >= .9)


def validate_output(output: Path, runs_root: Path) -> Path:
    output, runs_root = output.resolve(), runs_root.resolve()
    if not output.is_relative_to(runs_root) or output == runs_root:
        raise ValueError('Diagnostic output must be a new directory below ignored runs/')
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing diagnostic')
    return output


def trainable_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate_panel(model, batches, records, criterion, step: int) -> dict:
    model.eval()
    probabilities, losses = [], []
    with torch.no_grad():
        for inputs, labels in batches:
            logits = model(inputs)
            losses.append(float(criterion(logits, labels)))
            probabilities.extend(logits.softmax(-1).cpu().tolist())
    truths = [row['label'] for row in records]
    metrics = classification_metrics(truths, probabilities, 2)
    per_class = f1_score(truths, np.asarray(probabilities).argmax(1), labels=[0, 1], average=None, zero_division=0)
    metrics.update(f1_hc=float(per_class[0]), f1_mci=float(per_class[1]), mean_batch_loss=float(np.mean(losses)))
    return {'step': step, 'split': 'train', 'unit': 'one_window_per_participant', 'metrics': metrics,
            'gate_passed': learning_gate(metrics),
            'predictions': [{'example_id': row['example_id'], 'participant_id': row['participant_id'],
                             'label': row['label'], 'probabilities': probs} for row, probs in zip(records, probabilities)]}


def run_diagnostic(protocol: dict, output: Path, *, condition: str = 'both') -> dict:
    if (protocol.get('protocol_id') != PROTOCOL_ID or not protocol.get('baseline_only')
            or protocol.get('smoke') or protocol.get('pilot')
            or protocol.get('protocol_hash') != canonical_hash(resolved_identity(protocol))):
        raise ValueError('Expected unchanged resolved paper-baseline research protocol')
    if condition not in ('both', 'reference_lr', 'capacity'):
        raise ValueError('Unknown diagnostic condition')
    config = engine_config(protocol, source_job('en', 31))
    config['model'].update(head_numerics='legacy')
    config['updates'].update(forward_order='base_first')
    device = torch.device(config['runtime']['device'])
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('Explicit existing CUDA runtime required for this real-model diagnostic')
    if config['training']['precision'] != 'float32' or config['training']['batch_size'] != 2:
        raise ValueError('Expected the fixed float32 batch-two recipe')
    train_path = Path(config['data']['root']) / config['data']['speech_dir'] / 'train.csv'
    manifest_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()
    if manifest_sha != config['data_manifest_sha256']['train']:
        raise ValueError('Frozen TRAIN manifest hash differs')
    records = load_records(config['data'], 'train', 'en')
    panel = select_panel(records)
    original_loss = resolve_loss_metadata(config['training']['loss'], records, num_classes=2)
    stress_loss = resolve_loss_metadata({'type': 'cross_entropy'}, panel, num_classes=2)
    seed_everything(31)
    torch.set_num_threads(config['runtime'].get('num_threads', 4))
    model = build_model(config['model'], 2).to(device)
    update_info = configure_updates(model, config['updates'])
    collator = make_collator(config['model'], config['training']['max_length'])
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    initial = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    initial_rng = rng_state()
    initial_digest = trainable_digest(model)
    batches = []
    for index in range(0, len(panel), 2):
        batch = collator(panel[index:index+2])
        batches.append(({key: value.to(device) for key, value in batch['inputs'].items()}, batch['labels'].to(device)))
    settings = {'reference_lr': {'head_lr': 5e-6, 'lora_lr': 5e-6, 'max_steps': 40, 'loss': original_loss},
                'capacity': {'head_lr': 1e-3, 'lora_lr': 5e-5, 'max_steps': 200, 'loss': stress_loss}}
    report = {'schema_version': 1, 'kind': 'train_only_memorization_diagnostic', 'seed': 31,
              'protocol_hash': protocol['protocol_hash'], 'train_manifest_sha256': manifest_sha,
              'read_splits': ['train'], 'campaign_mutated': False, 'clinical_recipe_selected': False,
              'model_config': config['model'], 'update_config': config['updates'], 'updates': update_info,
              'initial_trainable_sha256': initial_digest, 'conditions': {},
              'gate': {'n': 16, 'per_class': 8, 'accuracy_min': .95, 'each_class_f1_min': .9},
              'limitations': ['TRAIN memorization only; no validation/test assessment or clinical LR selection.',
                             'Reference-LR condition uses full-TRAIN loss weights on a balanced selected panel, fixed LR and no scheduler; it is not a full baseline reproduction.',
                             'Capacity stress changes head/LoRA LR and loss together to test capacity, not attribute a causal fix.',
                             'Native initialization shared across conditions; historical PEFT initialization is checked separately.']}
    output.mkdir(parents=True)
    atomic_json(output / 'panel.json', {'seed': 31, 'records': [{key: value for key, value in row.items() if not key.startswith('_')} for row in panel]})
    atomic_json(output / 'report.json', report)
    for name in (settings if condition == 'both' else [condition]):
        spec = settings[name]
        with torch.no_grad():
            for key, parameter in trainable.items(): parameter.copy_(initial[key].to(device))
        restore_rng(initial_rng)
        if trainable_digest(model) != initial_digest:
            raise RuntimeError('Diagnostic conditions must start from identical trainable weights')
        criterion = SupervisedLoss(spec['loss']).to(device)
        groups = parameter_groups(model)
        optimizer = TimescaleOptimizer(groups['head'], groups['encoder'], lr=spec['head_lr'], slow_lr=spec['lora_lr'],
            head_interval=1, slow_interval=1, weight_decay=config['training']['weight_decay'],
            max_grad_norm=None, clip_scope='global')
        directory = output / name
        directory.mkdir()
        history = [evaluate_panel(model, batches, panel, criterion, 0)]
        atomic_json(directory / 'eval_0000.json', history[-1])
        result = {'settings': spec, 'initial_trainable_sha256': initial_digest, 'initialization_shared': True,
                  'status': 'running', 'history': history, 'step_trace': []}
        report['conditions'][name] = result
        atomic_json(output / 'report.json', report)
        started = time.perf_counter()
        for step in range(1, spec['max_steps'] + 1):
            # Fixed complete-panel cycles: all sixteen TRAIN examples appear
            # equally often, with no label-based batch resampling or RNG draw.
            inputs, labels = batches[(step - 1) % len(batches)]
            model.train()
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            missing = [key for key, p in trainable.items() if p.grad is None]
            if missing or any(not bool(torch.isfinite(p.grad).all()) for p in trainable.values()):
                raise FloatingPointError('Missing or nonfinite trainable gradient')
            grad_norm = math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in trainable.values()))
            optimizer.step()
            result['step_trace'].append({'step': step, 'loss': float(loss.detach()), 'gradient_l2': grad_norm,
                                         'head_lr': spec['head_lr'], 'lora_lr': spec['lora_lr']})
            del loss, logits
            if step % 20 == 0 or step == spec['max_steps']:
                item = evaluate_panel(model, batches, panel, criterion, step)
                item['trainable_delta_l2'] = math.sqrt(sum(float((p.detach().cpu().double() - initial[key].double()).square().sum()) for key, p in trainable.items()))
                history.append(item)
                atomic_json(directory / f'eval_{step:04d}.json', item)
                atomic_json(output / 'report.json', report)
                print(json.dumps({'condition': name, 'step': step, 'metrics': item['metrics'], 'gate_passed': item['gate_passed']}), flush=True)
                if item['gate_passed']: break
        statistics = optimizer.statistics()
        if statistics['fast_optimizer_steps'] != step or statistics['slow_optimizer_steps'] != step:
            raise RuntimeError('Both optimizer groups must update on every diagnostic step')
        final_digest = trainable_digest(model)
        if final_digest == initial_digest:
            raise RuntimeError('No trainable parameter changed during diagnostic')
        result.update(status='passed' if history[-1]['gate_passed'] else 'not_passed',
                      completed_steps=step, elapsed_seconds=time.perf_counter() - started,
                      final_trainable_sha256=final_digest, optimizer=statistics,
                      finite_gradients_every_step=True, both_optimizer_groups_updated_every_step=True)
        atomic_checkpoint(directory / 'trainable_final.pt', {'schema_version': 1, 'kind': 'diagnostic_trainable_only',
            'not_a_campaign_checkpoint': True, 'config': config, 'settings': spec, 'step': step,
            'initial_trainable_sha256': initial_digest, 'model_trainable_state': trainable,
            'optimizer_state': optimizer.state_dict(), 'rng_state': rng_state(), 'panel_ids': [row['example_id'] for row in panel]})
        atomic_json(output / 'report.json', report)
        del optimizer, criterion
    report['completed'] = True
    atomic_json(output / 'report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--condition', choices=('both', 'reference_lr', 'capacity'), default='both')
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[3]
    output = validate_output(args.output, repo / 'runs')
    report = run_diagnostic(json.loads(args.protocol.read_text()), output, condition=args.condition)
    print(json.dumps({'completed': report['completed'], 'conditions': {key: value['status'] for key, value in report['conditions'].items()}}))


if __name__ == '__main__':
    main()
