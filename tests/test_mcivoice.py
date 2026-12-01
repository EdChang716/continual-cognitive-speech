"""Real tiny Whisper encoder/decoder checks for the MCIVoice CAF port."""
from copy import deepcopy

import pytest
import torch

from ccspeech.models import LoRALinear, build_model, configure_updates, parameter_groups


def mcivoice_config(**extra):
    return {'modality': 'audio', 'architecture': 'mcivoice_caf', 'name': 'tiny-mcivoice',
            'pretrained': False, 'enc_use_layers': 2, 'dec_use_layers': 2,
            'hidden_size': 12, 'fusion_num_heads': 2, 'dropout': 0.0,
            'random_config': {'num_mel_bins': 8, 'd_model': 16, 'encoder_layers': 3,
                              'encoder_attention_heads': 2, 'encoder_ffn_dim': 24,
                              'decoder_layers': 3, 'decoder_attention_heads': 2,
                              'decoder_ffn_dim': 24, 'max_source_positions': 16,
                              'max_target_positions': 24, 'vocab_size': 24,
                              'pad_token_id': 0, 'bos_token_id': 1, 'eos_token_id': 2,
                              'decoder_start_token_id': 1, 'dropout': 0.0,
                              'attention_dropout': 0.0, 'activation_dropout': 0.0}, **extra}


def inputs():
    generator = torch.Generator().manual_seed(22)
    return {'input_features': torch.randn(2, 8, 32, generator=generator),
            'attention_mask': torch.tensor([[1] * 20 + [0] * 12, [1] * 32]),
            'decoder_input_ids': torch.tensor([[1, 5, 2, 0, 0], [1, 6, 8, 9, 2]]),
            'decoder_attention_mask': torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])}


def test_audio_and_transcript_both_change_predictions_and_retrieval_features():
    torch.manual_seed(9)
    model = build_model(mcivoice_config(), 2).eval()
    batch = inputs()
    audio_changed = {**batch, 'input_features': -batch['input_features']}
    text_changed = {**batch, 'decoder_input_ids': batch['decoder_input_ids'].clone()}
    text_changed['decoder_input_ids'][:, 1] = 17
    with torch.no_grad():
        logits, features = model(batch), model.encode(batch)
        assert logits.shape == (2, 2) and features.shape == (2, 32)
        for changed in (audio_changed, text_changed):
            assert (model(changed) - logits).abs().max() > 1e-8
            assert (model.encode(changed) - features).abs().max() > 1e-6
    metadata = model.metadata()
    assert metadata['architecture'] == 'mcivoice_caf'
    assert 'single pooled tokens' in metadata['fusion']
    assert 'acoustic attention unchanged' in metadata['masking']


def test_decoder_padding_values_length_and_batch_companion_do_not_change_predictions():
    model = build_model(mcivoice_config(), 2).eval()
    batch = inputs()
    short = {key: value[:1].clone() for key, value in batch.items()}
    short['decoder_input_ids'] = short['decoder_input_ids'][:, :3]
    short['decoder_attention_mask'] = short['decoder_attention_mask'][:, :3]
    padded = {key: value[:1].clone() for key, value in batch.items()}
    padded['decoder_input_ids'] = torch.tensor([[1, 5, 2, 14, 18, 12, 11, 13]])
    padded['decoder_attention_mask'] = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]])
    with torch.no_grad():
        for fn in (model, model.encode):
            reference = fn(short)
            assert torch.allclose(reference, fn(padded), atol=1e-6)
            assert torch.allclose(reference, fn(batch)[:1], atol=1e-6)


def test_retrieval_uses_backbone_only_and_masked_last_layer_means():
    model = build_model(mcivoice_config(), 2).eval()
    batch = inputs()
    with torch.no_grad():
        outputs = model.encoder(**batch, use_cache=False, return_dict=True)
        audio_mask = batch['attention_mask'][:, ::2].unsqueeze(-1)
        text_mask = batch['decoder_attention_mask'].unsqueeze(-1)
        expected = torch.cat(((outputs.encoder_last_hidden_state * audio_mask).sum(1) / audio_mask.sum(1),
                              (outputs.last_hidden_state * text_mask).sum(1) / text_mask.sum(1)), -1)
        for parameter in model.classifier.parameters():
            parameter.normal_(mean=100, std=5)
        hook = model.classifier.register_forward_hook(lambda *_: pytest.fail('encode called the added head'))
        assert torch.equal(model.encode(batch), expected)
        hook.remove()


@pytest.mark.parametrize('scope', ['encoder', 'decoder', 'both', 'decoder_cross_attention'])
@pytest.mark.parametrize('placement', ['early', 'late'])
def test_adapter_scope_placement_gradients_and_restore(scope, placement):
    torch.manual_seed(4)
    config = mcivoice_config()
    model = build_model(config, 2)
    base = deepcopy(model).eval()
    policy = {'policy': 'lora_classifier', 'scope': scope, 'placement': placement,
              'num_layers': 1, 'rank': 2, 'alpha': 4, 'dropout': 0.0}
    stats = configure_updates(model, policy)
    index = 0 if placement == 'early' else 2
    names = stats['adapter_modules']
    assert names and all(f'.layers.{index}.' in name for name in names)
    if scope == 'both':
        assert {name.split('.')[0] for name in names} == {'encoder', 'decoder'}
    else:
        expected_scope = 'decoder' if scope == 'decoder_cross_attention' else scope
        assert all(name.startswith(expected_scope + '.') for name in names)
    if scope == 'decoder_cross_attention':
        assert all('.encoder_attn.' in name for name in names)
        assert len(names) == 4
    model.eval()
    batch = inputs()
    with torch.no_grad():
        assert torch.allclose(base(batch), model(batch), atol=1e-6)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    model.train()
    if scope == 'encoder':
        assert model.encoder.encoder.training and not model.encoder.decoder.training
    elif scope in {'decoder', 'decoder_cross_attention'}:
        assert not model.encoder.encoder.training and model.encoder.decoder.training
    loss = torch.nn.functional.cross_entropy(model(batch), torch.tensor([0, 1]))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in model.named_parameters() if 'lora_B' in name)
    torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.2).step()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert torch.equal(before[name], parameter) and parameter.grad is None
    groups = parameter_groups(model)
    assert not {id(p) for p in groups['encoder']} & {id(p) for p in groups['head']}
    assert sum(p.numel() for group in groups.values() for p in group) == stats['trainable_parameters']
    restored = build_model(config, 2)
    configure_updates(restored, policy)
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval(); model.eval()
    with torch.no_grad():
        assert torch.equal(model(batch), restored(batch))


@pytest.mark.parametrize('policy', ['full', 'classifier_only', 'encoder_lora_only', 'lora_classifier'])
def test_complete_update_policies_and_independent_frozen_modes(policy):
    model = build_model(mcivoice_config(), 2)
    stats = configure_updates(model, {'policy': policy, 'rank': 2, 'dropout': 0.0})
    model.train()
    if policy == 'full':
        assert all(parameter.requires_grad for parameter in model.parameters())
        assert model.encoder.encoder.training and model.encoder.decoder.training
    elif policy == 'classifier_only':
        assert all(parameter.requires_grad for parameter in model.classifier.parameters())
        assert not any(parameter.requires_grad for parameter in model.encoder.parameters())
        assert not model.encoder.training and model.classifier.training
    elif policy == 'encoder_lora_only':
        assert stats['scope'] == 'encoder' and stats['head_trainable_parameters'] == 0
        assert not model.encoder.decoder.training and not model.classifier.training
    else:
        assert stats['scope'] == 'both'
        assert set(stats['selected_layers_by_scope']) == {'encoder', 'decoder'}
    model(inputs()).square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() for p in model.parameters() if p.requires_grad)


def test_incompatible_adapter_layout_rejected_and_repeat_policy_is_idempotent():
    model = build_model(mcivoice_config(), 2)
    policy = {'policy': 'lora_classifier', 'scope': 'decoder', 'rank': 2}
    assert configure_updates(model, policy) == configure_updates(model, policy)
    with pytest.raises(ValueError, match='different layer'):
        configure_updates(model, {**policy, 'scope': 'encoder'})
    with pytest.raises(ValueError, match='scope=encoder'):
        configure_updates(build_model(mcivoice_config(), 2), {'policy': 'encoder_lora_only', 'scope': 'decoder'})


def test_gradient_checkpointing_keeps_gradients_through_frozen_decoder():
    model = build_model(mcivoice_config(gradient_checkpointing=True), 2)
    configure_updates(model, {'policy': 'encoder_lora_only', 'rank': 2})
    model.train()
    model(inputs()).square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in model.named_parameters() if 'lora_B' in name)


def test_local_pretrained_loading_keeps_both_encoder_and_decoder_weights(tmp_path):
    original = build_model(mcivoice_config(), 2)
    original.encoder.save_pretrained(tmp_path)
    loaded = build_model(mcivoice_config(name=str(tmp_path), pretrained=True, local_files_only=True), 2)
    assert set(original.encoder.state_dict()) == set(loaded.encoder.state_dict())
    assert all(torch.equal(value, loaded.encoder.state_dict()[key])
               for key, value in original.encoder.state_dict().items())


@pytest.mark.parametrize('case', ['missing_text', 'missing_mask', 'empty_mask', 'nonbinary_mask', 'left_padding', 'too_long'])
def test_invalid_multimodal_inputs_fail_explicitly(case):
    model = build_model(mcivoice_config(), 2)
    batch = inputs()
    if case == 'missing_text':
        del batch['decoder_input_ids']
    elif case == 'missing_mask':
        del batch['attention_mask']
    elif case == 'empty_mask':
        batch['decoder_attention_mask'][0] = 0
    elif case == 'nonbinary_mask':
        batch['attention_mask'][0, 0] = 2
    elif case == 'left_padding':
        batch['decoder_attention_mask'][0] = torch.tensor([0, 0, 1, 1, 1])
    else:
        batch['decoder_input_ids'] = torch.ones(2, 25, dtype=torch.long)
        batch['decoder_attention_mask'] = torch.ones(2, 25, dtype=torch.long)
    with pytest.raises(ValueError):
        model(batch)


def test_invalid_layer_depth_and_modality_fail_explicitly():
    with pytest.raises(ValueError, match='enc_use_layers'):
        build_model(mcivoice_config(enc_use_layers=10), 2)
    with pytest.raises(ValueError, match='modality'):
        build_model(mcivoice_config(modality='text'), 2)


def _legacy_caf_reference(model, batch):
    """Reference CAF equations, independent of the port's mix/pool helpers.

    MCIVoice 80c2bfa models/fusion.py and CL 62fa211 model/fusion.py both
    omit Whisper padding masks and pool all positions before singleton CAF.
    """
    outputs = model.encoder(input_features=batch['input_features'],
                            decoder_input_ids=batch['decoder_input_ids'],
                            output_hidden_states=True, return_dict=True)
    head = model.classifier

    def pooled(states, weights, projection, score):
        stacked = torch.stack(states[-len(weights):], dim=0)
        mixed = (weights.softmax(0).view(-1, 1, 1, 1) * stacked).sum(0)
        attention = score(torch.tanh(projection(mixed))).softmax(dim=1)
        mean = (attention * mixed).sum(1)
        # Legacy computes mean + std, but CAF only uses the mean half.
        variance = (attention * (mixed - mean.unsqueeze(1)).square()).sum(1)
        statistics = torch.cat((mean, (variance + 1e-5).sqrt()), dim=-1)
        return statistics[:, :mixed.shape[-1]].unsqueeze(1)

    audio = pooled(outputs.encoder_hidden_states, head.enc_layer_weights, head.W_enc, head.v_enc)
    text = pooled(outputs.decoder_hidden_states, head.dec_layer_weights, head.W_dec, head.v_dec)
    audio_fused, _ = head.cross_attn_enc_to_dec(audio, text, text)
    text_fused, _ = head.cross_attn_dec_to_enc(text, audio, audio)
    return head.cross_fusion_head(torch.cat((audio_fused[:, 0], text_fused[:, 0]), dim=-1))


@pytest.mark.parametrize('use_lora', [False, True])
@pytest.mark.parametrize('dropout', [0.0, 0.1])
def test_legacy_padding_matches_reference_logits_and_gradients(use_lora, dropout):
    torch.manual_seed(91)
    model = build_model(mcivoice_config(padding_policy='legacy_unmasked', dropout=dropout), 2)
    if use_lora:
        configure_updates(model, {'policy': 'lora_classifier', 'scope': 'both',
                                 'placement': 'late', 'num_layers': 1,
                                 'rank': 2, 'alpha': 4, 'dropout': 0.0})
    with torch.no_grad():
        model.classifier.enc_layer_weights.copy_(torch.tensor([-.6, .3]))
        model.classifier.dec_layer_weights.copy_(torch.tensor([.4, -.2]))
        for name, parameter in model.named_parameters():
            if 'lora_B' in name:
                parameter.normal_(std=.03)
    model.train(dropout > 0)
    reference = deepcopy(model)
    batch = inputs()
    batch['decoder_input_ids'][0, 3:] = 2  # Actual legacy padding uses EOS.
    calls = []
    hook = model.encoder.register_forward_pre_hook(
        lambda _module, _args, kwargs: calls.append(set(kwargs)), with_kwargs=True)
    torch.manual_seed(119)
    actual = model(batch)
    hook.remove()
    assert 'attention_mask' not in calls[0] and 'decoder_attention_mask' not in calls[0]
    assert model.classifier.need_attention_weights is True
    torch.manual_seed(119)
    expected = _legacy_caf_reference(reference, batch)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    actual.square().sum().backward()
    expected.square().sum().backward()
    reference_parameters = dict(reference.named_parameters())
    checked = 0
    for name, parameter in model.named_parameters():
        other = reference_parameters[name]
        assert (parameter.grad is None) == (other.grad is None)
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, rtol=1e-4, atol=2e-7)
            checked += 1
    assert checked > 20


def test_legacy_pooling_and_retrieval_include_padding_and_report_policy():
    torch.manual_seed(91)
    model = build_model(mcivoice_config(padding_policy='legacy_unmasked'), 2).eval()
    batch = inputs()
    batch['decoder_input_ids'][0, 3:] = 2
    full_masks = {**batch, 'attention_mask': torch.ones_like(batch['attention_mask']),
                  'decoder_attention_mask': torch.ones_like(batch['decoder_attention_mask'])}
    short = {key: value[:1].clone() for key, value in batch.items()}
    short['decoder_input_ids'] = short['decoder_input_ids'][:, :3]
    short['decoder_attention_mask'] = short['decoder_attention_mask'][:, :3]
    with torch.no_grad():
        outputs = model.encoder(input_features=batch['input_features'],
                                decoder_input_ids=batch['decoder_input_ids'], return_dict=True)
        expected_features = torch.cat((outputs.encoder_last_hidden_state.mean(1),
                                       outputs.last_hidden_state.mean(1)), dim=-1)
        torch.testing.assert_close(model.encode(batch), expected_features)
        for fn in (model, model.encode):
            torch.testing.assert_close(fn(batch), fn(full_masks), rtol=0, atol=0)
            # Preserve the historical batch-padding dependence deliberately.
            assert (fn(batch)[:1] - fn(short)).abs().max() > 1e-8
    metadata = model.metadata()
    assert metadata['padding_policy'] == 'legacy_unmasked'
    assert 'include padding' in metadata['masking']
    assert 'unmasked' in metadata['pooling'] and 'unmasked' in metadata['retrieval_features']


def test_default_padding_equals_explicit_masked_policy_with_identical_weights():
    torch.manual_seed(91)
    default = build_model(mcivoice_config(), 2).eval()
    explicit = build_model(mcivoice_config(padding_policy='masked'), 2).eval()
    explicit.load_state_dict(default.state_dict(), strict=True)
    batch = inputs()
    with torch.no_grad():
        torch.testing.assert_close(default(batch), explicit(batch), rtol=0, atol=0)
        torch.testing.assert_close(default.encode(batch), explicit.encode(batch), rtol=0, atol=0)
    assert default.padding_policy == 'masked'
    assert default.metadata()['padding_policy'] == 'masked'
    assert default.classifier.need_attention_weights is False
    assert default.model_config.get('padding_policy') is None


@pytest.mark.parametrize('policy', ['automatic', None, True])
def test_invalid_padding_policy_fails_explicitly(policy):
    with pytest.raises(ValueError, match='padding_policy'):
        build_model(mcivoice_config(padding_policy=policy), 2)


def _pinned_caf_head_reference(model, batch):
    """Captured MCIVoice 80c2bfa source arithmetic, independent of port helpers.

    models/fusion.py::_mix_top_layers, _attentive_stats, and cross_attention
    forward; source SHA256 6f1f4dcf13a53aa6cad232f86f52c1b68b695eb5f082ca3eef4fc7d7f9920f93.
    The shared backbone avoids conflating its backend/cache choice with head
    arithmetic. The private audit separately executes the actual old class
    and PEFT adapters against the native port on mapped identical weights.
    """
    outputs = model.encoder(input_features=batch['input_features'],
                            decoder_input_ids=batch['decoder_input_ids'],
                            output_hidden_states=True, use_cache=False, return_dict=True)
    head = model.classifier

    def mix(hidden_states, use_layers, layer_weights):
        top = hidden_states[-use_layers:]
        hs = torch.stack(top, dim=0)
        w = torch.softmax(layer_weights, dim=0).view(use_layers, 1, 1, 1)
        return (w * hs).sum(dim=0)

    def stats(H, W, v):
        scores = v(torch.tanh(W(H))).squeeze(-1)
        attn = torch.softmax(scores, dim=-1).unsqueeze(-1)
        mu = (attn * H).sum(dim=1)
        var = (attn * (H - mu.unsqueeze(1)) ** 2).sum(dim=1)
        return torch.cat([mu, torch.sqrt(var + 1e-5)], dim=-1)

    enc_H = mix(outputs.encoder_hidden_states, len(head.enc_layer_weights), head.enc_layer_weights)
    dec_H = mix(outputs.decoder_hidden_states, len(head.dec_layer_weights), head.dec_layer_weights)
    enc_vec = stats(enc_H, head.W_enc, head.v_enc)[:, :enc_H.shape[-1]]
    dec_vec = stats(dec_H, head.W_dec, head.v_dec)[:, :dec_H.shape[-1]]
    enc_token, dec_token = enc_vec.unsqueeze(1), dec_vec.unsqueeze(1)
    enc_enriched, _ = head.cross_attn_enc_to_dec(enc_token, dec_token, dec_token)
    dec_enriched, _ = head.cross_attn_dec_to_enc(dec_token, enc_token, enc_token)
    return head.cross_fusion_head(torch.cat([enc_enriched.squeeze(1), dec_enriched.squeeze(1)], dim=-1))


@pytest.mark.parametrize('training,checkpointing', [(False, False), (True, False), (True, True)])
def test_opt_in_legacy_head_matches_pinned_arithmetic_and_gradients_exactly(training, checkpointing):
    config = mcivoice_config(padding_policy='legacy_unmasked', head_numerics='legacy',
                            dropout=.1, enc_use_layers=10, dec_use_layers=10,
                            gradient_checkpointing=checkpointing)
    config['random_config'].update(encoder_layers=12, decoder_layers=12)
    torch.manual_seed(31)
    model = build_model(config, 2)
    configure_updates(model, {'policy': 'lora_classifier', 'scope': 'both', 'placement': 'late',
                              'num_layers': 2, 'rank': 4, 'alpha': 8, 'dropout': .05})
    with torch.no_grad():
        model.classifier.enc_layer_weights.copy_(torch.linspace(-.6, .3, 10))
        model.classifier.dec_layer_weights.copy_(torch.linspace(.4, -.2, 10))
        for name, parameter in model.named_parameters():
            if 'lora_B' in name:
                parameter.normal_(std=.03)
    model.train(training)
    reference = deepcopy(model)
    batch = inputs()
    batch['decoder_input_ids'][0, 3:] = 2
    torch.manual_seed(117)
    actual = model(batch)
    torch.manual_seed(117)
    expected = _pinned_caf_head_reference(reference, batch)
    assert torch.equal(actual, expected)
    labels = torch.tensor([0, 1])
    torch.nn.functional.cross_entropy(actual, labels).backward()
    torch.nn.functional.cross_entropy(expected, labels).backward()
    counterparts = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        other = counterparts[name]
        if parameter.grad is None or other.grad is None:
            assert parameter.grad is None and other.grad is None
        else:
            assert torch.equal(parameter.grad, other.grad), name
    assert model.metadata()['head_numerics'] == 'legacy'


def test_head_numerics_state_compatibility_and_default_behavior():
    config = mcivoice_config(padding_policy='legacy_unmasked')
    default = build_model(config, 2).eval()
    explicit = build_model({**config, 'head_numerics': 'current'}, 2).eval()
    legacy = build_model({**config, 'head_numerics': 'legacy'}, 2).eval()
    explicit.load_state_dict(default.state_dict(), strict=True)
    legacy.load_state_dict(default.state_dict(), strict=True)
    default.load_state_dict(legacy.state_dict(), strict=True)
    assert set(default.state_dict()) == set(legacy.state_dict())
    with torch.no_grad():
        assert torch.equal(default(inputs()), explicit(inputs()))
    assert default.metadata()['head_numerics'] == explicit.metadata()['head_numerics'] == 'current'
    assert default.model_config.get('head_numerics') is None


@pytest.mark.parametrize('mode', ['automatic', None, True])
def test_invalid_head_numerics_fails_explicitly(mode):
    with pytest.raises(ValueError, match='head_numerics'):
        build_model(mcivoice_config(head_numerics=mode), 2)


def test_legacy_head_numerics_cannot_silently_disable_masked_pooling():
    with pytest.raises(ValueError, match='requires padding_policy=legacy_unmasked'):
        build_model(mcivoice_config(head_numerics='legacy'), 2)
