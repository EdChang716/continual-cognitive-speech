"""MCIVoice CAF: Whisper acoustic/conditioned-transcript pooled fusion.

Adapted from MCIVoice_multilingual models/fusion.py. CAF attends between one
pooled token per stream; it does not learn frame-to-word alignment. This port
masks pooling and decoder padding by default. ``legacy_unmasked`` explicitly
restores the reference implementation's padding behavior for recipe comparisons.
``head_numerics=legacy`` additionally retains its original reduction order and
mean/std pooling computation, including the unused standard-deviation half.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn


def _positive_integer(value: Any, name: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must not exceed {maximum}")
    return value


def _mask(mask: Tensor, shape: tuple[int, int], name: str) -> Tensor:
    if mask.ndim != 2 or tuple(mask.shape) != shape:
        raise ValueError(f"{name} must match sequence shape {shape}")
    if not torch.all((mask == 0) | (mask == 1)) or not torch.all(mask.sum(1) > 0):
        raise ValueError(f"{name} must be binary with at least one valid position")
    return mask.bool()


def _mean(hidden: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(hidden.dtype).unsqueeze(-1)
    return (hidden * weights).sum(1) / weights.sum(1)


class CAFFusionHead(nn.Module):
    """Learned layer mixtures, masked attentive means, pooled CAF and MLP."""

    def __init__(self, dimension: int, classes: int, enc_layers: int, dec_layers: int,
                 heads: int, hidden: int, dropout: float, *, legacy_attention: bool = False,
                 head_numerics: str = 'current'):
        super().__init__()
        if head_numerics not in ('current', 'legacy'):
            raise ValueError('head_numerics must be current or legacy')
        self.head_numerics = head_numerics
        self.need_attention_weights = legacy_attention
        self.enc_layer_weights = nn.Parameter(torch.zeros(enc_layers))
        self.dec_layer_weights = nn.Parameter(torch.zeros(dec_layers))
        self.W_enc = nn.Linear(dimension, dimension)
        self.v_enc = nn.Linear(dimension, 1, bias=False)
        self.W_dec = nn.Linear(dimension, dimension)
        self.v_dec = nn.Linear(dimension, 1, bias=False)
        self.cross_attn_enc_to_dec = nn.MultiheadAttention(dimension, heads, dropout=dropout, batch_first=True)
        self.cross_attn_dec_to_enc = nn.MultiheadAttention(dimension, heads, dropout=dropout, batch_first=True)
        self.cross_fusion_head = nn.Sequential(nn.Linear(2 * dimension, hidden), nn.GELU(),
                                               nn.Dropout(dropout), nn.Linear(hidden, classes))

    def _mix(self, states: tuple[Tensor, ...], weights: Tensor) -> Tensor:
        if self.head_numerics == 'legacy':
            # MCIVoice 80c2bfa models/fusion.py::_mix_top_layers. Retain its
            # stacked reduction rather than an algebraically equivalent sum.
            stacked = torch.stack(states[-len(weights):], dim=0)
            factors = torch.softmax(weights, dim=0).view(len(weights), 1, 1, 1)
            return (factors * stacked).sum(dim=0)
        # Match the original CAF's last-K hidden-layer mixture, without stacking
        # an additional K x batch x frames x dimension activation tensor.
        return sum(weight * state for weight, state in
                   zip(weights.softmax(0).unbind(), states[-len(weights):]))

    def _pool(self, hidden: Tensor, mask: Tensor, projection: nn.Module, score: nn.Module) -> Tensor:
        if self.head_numerics == 'legacy':
            # Preserve the original mean+std calculation and sliced layout.
            # Although CAF discards std, simplifying this graph changes some
            # floating-point gradients and subsequent Adam updates.
            scores = score(torch.tanh(projection(hidden))).squeeze(-1)
            attention = torch.softmax(scores, dim=-1).unsqueeze(-1)
            mean = (attention * hidden).sum(dim=1)
            variance = (attention * (hidden - mean.unsqueeze(1)) ** 2).sum(dim=1)
            statistics = torch.cat([mean, torch.sqrt(variance + 1e-5)], dim=-1)
            return statistics[:, :hidden.shape[-1]]
        logits = score(torch.tanh(projection(hidden))).squeeze(-1)
        weights = logits.masked_fill(~mask, float('-inf')).softmax(-1)
        return (weights.unsqueeze(-1) * hidden).sum(1)

    def forward(self, outputs: Any, audio_mask: Tensor, text_mask: Tensor) -> Tensor:
        audio = self._mix(outputs.encoder_hidden_states, self.enc_layer_weights)
        text = self._mix(outputs.decoder_hidden_states, self.dec_layer_weights)
        audio = self._pool(audio, audio_mask, self.W_enc, self.v_enc).unsqueeze(1)
        text = self._pool(text, text_mask, self.W_dec, self.v_dec).unsqueeze(1)
        # Sequence length is one: the attention weight is trivial, as in the
        # reference CAF. Retain its learned value/output projections faithfully.
        audio_fused, _ = self.cross_attn_enc_to_dec(audio, text, text, need_weights=self.need_attention_weights)
        text_fused, _ = self.cross_attn_dec_to_enc(text, audio, audio, need_weights=self.need_attention_weights)
        return self.cross_fusion_head(torch.cat((audio_fused[:, 0], text_fused[:, 0]), dim=-1))


class MCIVoiceClassifier(nn.Module):
    """Shared CL interface; ``encoder`` intentionally owns the full backbone."""

    def __init__(self, backbone: nn.Module, config: dict[str, Any], num_classes: int):
        super().__init__()
        if config.get('modality') != 'audio' or num_classes < 2:
            raise ValueError('MCIVoice requires audio modality and at least two classes')
        self.encoder = backbone
        self.architecture = 'mcivoice_caf'
        self.modality = 'audio'
        self.model_name = config.get('name', 'openai/whisper-medium')
        self.model_config = deepcopy(config)
        self.padding_policy = config.get('padding_policy', 'masked')
        if self.padding_policy not in ('masked', 'legacy_unmasked'):
            raise ValueError('MCIVoice padding_policy must be masked or legacy_unmasked')
        self.head_numerics = config.get('head_numerics', 'current')
        if self.head_numerics not in ('current', 'legacy'):
            raise ValueError('MCIVoice head_numerics must be current or legacy')
        if self.head_numerics == 'legacy' and self.padding_policy != 'legacy_unmasked':
            raise ValueError('Legacy head_numerics requires padding_policy=legacy_unmasked')
        self.num_classes = num_classes
        self.feature_dim = 2 * backbone.config.d_model
        self.resolved_revision = getattr(backbone.config, '_commit_hash', None)
        enc_layers = _positive_integer(config.get('enc_use_layers', 10), 'enc_use_layers', backbone.config.encoder_layers)
        dec_layers = _positive_integer(config.get('dec_use_layers', 10), 'dec_use_layers', backbone.config.decoder_layers)
        heads = _positive_integer(config.get('fusion_num_heads', 4), 'fusion_num_heads')
        hidden = _positive_integer(config.get('hidden_size', 128), 'hidden_size')
        dropout = float(config.get('dropout', .1))
        if backbone.config.d_model % heads or not 0 <= dropout < 1:
            raise ValueError('CAF heads must divide d_model and dropout must be in [0, 1)')
        self.classifier = CAFFusionHead(backbone.config.d_model, num_classes, enc_layers, dec_layers,
                                        heads, hidden, dropout,
                                        legacy_attention=self.padding_policy == 'legacy_unmasked',
                                        head_numerics=self.head_numerics)

    def train(self, mode: bool = True) -> 'MCIVoiceClassifier':
        super().train(mode)
        for module in (self.encoder, self.encoder.encoder, self.encoder.decoder, self.classifier):
            if not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()
        return self

    def input_keys(self) -> tuple[str, ...]:
        return 'input_features', 'attention_mask', 'decoder_input_ids', 'decoder_attention_mask'

    def metadata(self) -> dict[str, Any]:
        legacy = self.padding_policy == 'legacy_unmasked'
        return {'name': self.model_name, 'modality': self.modality, 'architecture': self.architecture,
                'num_classes': self.num_classes, 'feature_dim': self.feature_dim,
                'pretrained': self.model_config.get('pretrained', True),
                'requested_revision': self.model_config.get('revision'), 'resolved_revision': self.resolved_revision,
                'fusion': 'CAF bidirectional attention between single pooled tokens; no token/frame alignment',
                'padding_policy': self.padding_policy,
                'head_numerics': self.head_numerics,
                'caf_attention_need_weights': self.classifier.need_attention_weights,
                'pooling': ('unmasked attentive mean over all positions; original CAF standard deviation is unused'
                            if legacy else 'masked attentive mean; original CAF standard deviation is unused'),
                'masking': ('legacy: no audio/decoder padding masks passed to Whisper; both pooling streams include padding'
                            if legacy else 'decoder attention and both pooling streams masked; Whisper fixed-window acoustic attention unchanged'),
                'retrieval_features': ('concatenated unmasked means of last encoder and decoder hidden states; excludes added head'
                                       if legacy else 'concatenated masked means of last encoder and decoder hidden states; excludes added head')}

    def _backbone(self, batch: dict[str, Tensor], *, hidden_states: bool):
        missing = set(self.input_keys()) - set(batch)
        if missing:
            raise ValueError(f'MCIVoice requires inputs: {sorted(missing)}')
        features, tokens = batch['input_features'], batch['decoder_input_ids']
        if features.ndim != 3 or tokens.ndim != 2 or features.shape[0] != tokens.shape[0]:
            raise ValueError('MCIVoice requires [batch, mel, frames] audio and [batch, tokens] transcript')
        frame_mask = _mask(batch['attention_mask'], (features.shape[0], features.shape[2]), 'attention_mask')
        text_mask = _mask(batch['decoder_attention_mask'], tuple(tokens.shape), 'decoder_attention_mask')
        # Right padding keeps Whisper absolute token positions unchanged.
        if (text_mask[:, 1:] & ~text_mask[:, :-1]).any():
            raise ValueError('decoder_attention_mask must use contiguous right padding')
        if tokens.shape[1] > self.encoder.config.max_target_positions:
            raise ValueError('Transcript exceeds Whisper maximum decoder positions')
        backbone_inputs = dict(input_features=features, decoder_input_ids=tokens,
                               output_hidden_states=hidden_states, use_cache=False, return_dict=True)
        if self.padding_policy == 'masked':
            backbone_inputs.update(attention_mask=frame_mask, decoder_attention_mask=text_mask)
        # Legacy CAF supplied only acoustic features and decoder IDs. In that
        # mode, EOS-valued padding participates in the decoder and both pools.
        outputs = self.encoder(**backbone_inputs)
        audio_mask = frame_mask[:, ::2]
        if audio_mask.shape[1] != outputs.encoder_last_hidden_state.shape[1]:
            raise ValueError('Invalid downsampled Whisper frame mask')
        if self.padding_policy == 'legacy_unmasked':
            audio_mask, text_mask = torch.ones_like(audio_mask), torch.ones_like(text_mask)
        return outputs, audio_mask, text_mask

    def encode(self, batch: dict[str, Tensor]) -> Tensor:
        outputs, audio_mask, text_mask = self._backbone(batch, hidden_states=False)
        return torch.cat((_mean(outputs.encoder_last_hidden_state, audio_mask),
                          _mean(outputs.last_hidden_state, text_mask)), dim=-1)

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        outputs, audio_mask, text_mask = self._backbone(batch, hidden_states=True)
        return self.classifier(outputs, audio_mask, text_mask)


def build_mcivoice(config: dict[str, Any], num_classes: int) -> MCIVoiceClassifier:
    from transformers import WhisperConfig, WhisperModel

    if config.get('modality') != 'audio':
        raise ValueError('mcivoice_caf requires model.modality=audio')
    name = config.get('name', 'openai/whisper-medium')
    kwargs = {'local_files_only': bool(config.get('local_files_only', False))}
    for key in ('revision', 'cache_dir'):
        if config.get(key):
            kwargs[key] = config[key]
    if config.get('pretrained', True):
        backbone = WhisperModel.from_pretrained(name, **kwargs)
    else:
        if not isinstance(config.get('random_config'), dict) or not config['random_config']:
            raise ValueError('pretrained=False requires an explicit random_config')
        backbone = WhisperModel(WhisperConfig(**config['random_config']))
    if config.get('gradient_checkpointing', False):
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return MCIVoiceClassifier(backbone, config, num_classes)
