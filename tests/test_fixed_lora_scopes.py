"""Strict scope switches preserve an existing two-sided Whisper LoRA baseline."""
from copy import deepcopy

import pytest
import torch

from ccspeech.models import LoRALinear, build_model, configure_updates, parameter_groups
from ccspeech.models.updates import select_fixed_lora_scope


FUSION_MODULES = (
    'classifier.cross_attn_enc_to_dec',
    'classifier.cross_attn_dec_to_enc',
    'classifier.cross_fusion_head',
)


@pytest.fixture
def baseline():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    config = {
        'modality': 'audio', 'architecture': 'mcivoice_caf', 'name': 'tiny-fixed-lora',
        'pretrained': False, 'enc_use_layers': 2, 'dec_use_layers': 2,
        'hidden_size': 6, 'fusion_num_heads': 2, 'dropout': 0.0,
        'gradient_checkpointing': True,
        'random_config': {
            'num_mel_bins': 4, 'd_model': 8, 'encoder_layers': 2, 'decoder_layers': 2,
            'encoder_attention_heads': 2, 'decoder_attention_heads': 2,
            'encoder_ffn_dim': 12, 'decoder_ffn_dim': 12,
            'max_source_positions': 8, 'max_target_positions': 8, 'vocab_size': 16,
            'pad_token_id': 0, 'bos_token_id': 1, 'eos_token_id': 2,
            'decoder_start_token_id': 1, 'dropout': 0.0, 'attention_dropout': 0.0,
            'activation_dropout': 0.0,
        },
    }
    model = build_model(config, 2)
    configure_updates(model, {
        'policy': 'lora_classifier', 'scope': 'both', 'placement': 'late',
        'num_layers': 1, 'rank': 2, 'alpha': 4, 'dropout': 0.0,
    })
    # Represent an already trained baseline, not only zero-initialized B tensors.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LoRALinear):
                module.lora_B.normal_(std=0.03)
    batch = {
        'input_features': torch.randn(2, 4, 16),
        'attention_mask': torch.tensor([[1] * 12 + [0] * 4, [1] * 16]),
        'decoder_input_ids': torch.tensor([[1, 5, 2, 0], [1, 6, 9, 2]]),
        'decoder_attention_mask': torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
    }
    yield model, batch, config
    torch.set_num_threads(previous_threads)


def expected_adapters(side):
    targets = [f'self_attn.{projection}' for projection in ('q_proj', 'k_proj', 'v_proj', 'out_proj')]
    if side == 'decoder':
        targets += [f'encoder_attn.{projection}' for projection in ('q_proj', 'k_proj', 'v_proj', 'out_proj')]
    targets += ['fc1', 'fc2']
    return {f'encoder.{side}.layers.1.{target}' for target in targets}


def expected_trainable(scope):
    if scope == 'fusion_classifier':
        names = {f'{module}.{parameter}' for module in FUSION_MODULES[:2]
                 for parameter in ('in_proj_weight', 'in_proj_bias', 'out_proj.weight', 'out_proj.bias')}
        names |= {f'classifier.cross_fusion_head.{layer}.{parameter}'
                  for layer in (0, 3) for parameter in ('weight', 'bias')}
        return names
    sides = ('encoder', 'decoder') if scope == 'both' else (scope,)
    return {f'{adapter}.{part}' for side in sides for adapter in expected_adapters(side)
            for part in ('lora_A', 'lora_B')}


def test_switches_preserve_all_weights_layout_objects_and_predictions(baseline):
    model, batch, _ = baseline
    # Source baseline still uses legacy all-added-head plus both-adapter training.
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())
    assert all(parameter.requires_grad for name, parameter in model.named_parameters() if '.lora_' in name)
    state = deepcopy(model.state_dict())
    parameters = {name: id(parameter) for name, parameter in model.named_parameters()}
    modules = {name: id(module) for name, module in model.named_modules()}
    model.eval()
    with torch.no_grad():
        logits = model(batch)
    reports = []
    for scope in ('encoder', 'decoder', 'both', 'fusion_classifier', 'encoder'):
        report = select_fixed_lora_scope(model, scope)
        reports.append(report)
        assert {name for name, p in model.named_parameters() if p.requires_grad} == expected_trainable(scope)
        assert set(report['trainable_parameter_names']) == expected_trainable(scope)
        assert set(report['adapter_modules']) == expected_adapters('encoder') | expected_adapters('decoder')
        assert not report['original_whisper_weights_trainable']
        assert not report['layer_mixture_and_attentive_pooling_trainable']
        assert report['trainable_head_modules'] == (list(FUSION_MODULES) if scope == 'fusion_classifier' else [])
        assert {name: id(p) for name, p in model.named_parameters()} == parameters
        assert {name: id(module) for name, module in model.named_modules()} == modules
        assert all(torch.equal(value, model.state_dict()[name]) for name, value in state.items())
        with torch.no_grad():
            assert torch.equal(logits, model(batch))
        groups = parameter_groups(model)
        assert report['trainable_parameters'] == sum(p.numel() for group in groups.values() for p in group)
    assert len({r['adapter_layout_sha256'] for r in reports}) == 1
    assert reports[0] == reports[-1]
    assert reports[0]['selected_layers_by_scope'] == {'encoder': [1]}
    assert reports[1]['selected_layers_by_scope'] == {'decoder': [1]}
    assert reports[2]['selected_layers_by_scope'] == {'encoder': [1], 'decoder': [1]}
    assert reports[3]['selected_layers_by_scope'] == {}


@pytest.mark.parametrize('scope', ['encoder', 'decoder', 'both', 'fusion_classifier'])
def test_backward_and_adamw_update_only_selected_existing_parameters(baseline, scope):
    model, batch, _ = baseline
    report = select_fixed_lora_scope(model, scope)
    model.train()
    if scope == 'fusion_classifier':
        assert not model.encoder.training and model.classifier.training
    else:
        assert not model.classifier.training
        assert model.encoder.encoder.training == (scope in {'encoder', 'both'})
        assert model.encoder.decoder.training == (scope in {'decoder', 'both'})
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01, weight_decay=.01)
    torch.nn.functional.cross_entropy(model(batch), torch.tensor([0, 1])).backward()
    expected = expected_trainable(scope)
    for name, parameter in model.named_parameters():
        if name in expected:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        else:
            assert parameter.grad is None, name
    for side in ('encoder', 'decoder'):
        if scope in {side, 'both'}:
            for part in ('lora_A', 'lora_B'):
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for name, p in model.named_parameters()
                           if name in expected and name.startswith(f'encoder.{side}.') and name.endswith(part))
    optimizer.step()
    changed = {name for name, p in model.named_parameters() if not torch.equal(before[name], p)}
    assert changed and changed <= expected
    if scope == 'fusion_classifier':
        for module in FUSION_MODULES:
            assert any(name.startswith(module + '.') for name in changed)
        assert report['encoder_trainable_parameters'] == 0
    else:
        assert report['head_trainable_parameters'] == 0
        for side in ('encoder', 'decoder'):
            assert any(name.startswith(f'encoder.{side}.') for name in changed) == (scope in {side, 'both'})


def test_switch_clears_stale_gradients_even_for_existing_optimizer(baseline):
    model, batch, _ = baseline
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01, weight_decay=.01)
    model.train()
    torch.nn.functional.cross_entropy(model(batch), torch.tensor([0, 1])).backward()
    optimizer.step()  # Leave gradients and Adam moments present across the scope boundary.
    before = deepcopy(model.state_dict())
    report = select_fixed_lora_scope(model, 'encoder')
    assert report['pending_gradients_cleared'] and report['optimizer_rebuild_required']
    assert all(p.grad is None for p in model.parameters())
    optimizer.step()
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())


@pytest.mark.parametrize('case', ['invalid_scope', 'wrong_architecture', 'no_adapters', 'one_side',
                                  'missing_fusion', 'unexpected_adapter', 'cross_component_alias'])
def test_invalid_scope_or_layout_fails_before_mutating_trainability(baseline, case):
    model, _, config = baseline
    scope = 'encoder'
    if case == 'invalid_scope':
        scope = 'encoder_lora'
    elif case == 'wrong_architecture':
        model.architecture = 'encoder_classifier'
    elif case in {'no_adapters', 'one_side'}:
        model = build_model(config, 2)
        if case == 'one_side':
            configure_updates(model, {'policy': 'lora_classifier', 'scope': 'encoder', 'rank': 2})
    elif case == 'missing_fusion':
        del model.classifier.cross_attn_dec_to_enc
    elif case == 'unexpected_adapter':
        model.classifier.other_adapter = LoRALinear(torch.nn.Linear(8, 8), 2, 4, 0)
    else:
        model.classifier.alias = model.encoder.encoder.layers[1].self_attn.q_proj.lora_A
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    gradients = {name: p.grad for name, p in model.named_parameters()}
    state = deepcopy(model.state_dict())
    with pytest.raises(ValueError):
        select_fixed_lora_scope(model, scope)
    assert {name: p.requires_grad for name, p in model.named_parameters()} == flags
    assert all(p.grad is gradients[name] for name, p in model.named_parameters())
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in state.items())


def test_strict_checkpoint_restore_retains_layout_for_later_scope_switch(baseline, tmp_path):
    model, batch, config = baseline
    path = tmp_path / 'baseline.pt'
    torch.save(model.state_dict(), path)
    restored = build_model(config, 2)
    configure_updates(restored, {'policy': 'lora_classifier', 'scope': 'both', 'placement': 'late',
                                 'num_layers': 1, 'rank': 2, 'alpha': 4, 'dropout': 0.0})
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    original_report = select_fixed_lora_scope(model, 'encoder')
    restored_report = select_fixed_lora_scope(restored, 'decoder')
    assert original_report['adapter_layout'] == restored_report['adapter_layout']
    model.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.equal(model(batch), restored(batch))
