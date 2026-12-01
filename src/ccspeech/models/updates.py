"""Select trainable modules and inject native low-rank linear adapters."""
from __future__ import annotations

import math
import hashlib
import json
from collections.abc import Iterable

import torch
from torch import Tensor, nn

from .backbones import Classifier

POLICIES = {"full", "classifier_only", "encoder_lora_only", "lora_classifier"}
FIXED_LORA_SCOPES = frozenset({"encoder", "decoder", "both", "fusion_classifier"})


class LoRALinear(nn.Module):
    """Frozen W plus alpha/r * B(A(dropout(x))), with zero-initialized B."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float,
                 *, forward_order: str = "adapter_first"):
        super().__init__()
        if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid LoRA alpha or dropout")
        if forward_order not in ("adapter_first", "base_first"):
            raise ValueError("LoRA forward_order must be adapter_first or base_first")
        self.forward_order = forward_order
        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base.requires_grad_(False)

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, inputs: Tensor) -> Tensor:
        if self.forward_order == "base_first":
            # PEFT Linear.forward evaluates this branch before the adapter.
            # Preserve that graph order for strict legacy numerical audits.
            result = self.base(inputs)
            residual = torch.nn.functional.linear(self.dropout(inputs), self.lora_A)
            residual = torch.nn.functional.linear(residual, self.lora_B)
            return result + residual * self.scaling
        residual = torch.nn.functional.linear(self.dropout(inputs), self.lora_A)
        residual = torch.nn.functional.linear(residual, self.lora_B)
        return self.base(inputs) + residual * self.scaling


def _layers(model: Classifier) -> nn.ModuleList:
    if model.modality == "text":
        return model.encoder.encoder.layer
    return model.encoder.layers


def _layer_indices(total: int, placement: str, count: int | None) -> list[int]:
    if placement not in {"all", "early", "late"}:
        raise ValueError("LoRA placement must be all, early, or late")
    if count is None:
        count = total
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= total:
        raise ValueError(f"num_layers must be in 1..{total}")
    if placement == "all":
        if count != total:
            raise ValueError("placement=all must select all layers; use early/late for a subset")
        return list(range(total))
    return list(range(count)) if placement == "early" else list(range(total - count, total))


def _matches(name: str, targets: Iterable[str]) -> bool:
    return any(name == target or name.endswith("." + target) for target in targets)


def configure_updates(model: Classifier, config: dict) -> dict:
    """Apply a policy to a common trained checkpoint and report exact modules.

    Reapplying the same LoRA placement/rank is supported for checkpoint restore;
    changing adapter layouts on an already adapted model is an explicit error.
    """
    policy = config.get("policy", config.get("name", "full"))
    if policy not in POLICIES:
        raise ValueError(f"Unknown update policy: {policy}")
    forward_order = config.get("forward_order", "adapter_first")
    if forward_order not in ("adapter_first", "base_first"):
        raise ValueError("LoRA forward_order must be adapter_first or base_first")
    model.requires_grad_(False)
    selected = []
    selected_by_scope = {}
    scope = "both" if getattr(model, "architecture", None) == "mcivoice_caf" else "encoder"
    adapted_names = []
    existing = {name: module for name, module in model.encoder.named_modules() if isinstance(module, LoRALinear)}
    if policy == "full":
        if existing:
            raise ValueError("Full updating requires a model without injected adapters")
        model.requires_grad_(True)
    elif policy == "classifier_only":
        model.classifier.requires_grad_(True)
    else:
        multimodal = getattr(model, "architecture", None) == "mcivoice_caf"
        scope = config.get("scope", "both" if multimodal and policy == "lora_classifier" else "encoder")
        if scope not in {"encoder", "decoder", "both", "decoder_cross_attention"}:
            raise ValueError("Unknown LoRA scope")
        if (not multimodal or policy == "encoder_lora_only") and scope != "encoder":
            raise ValueError("This model or encoder_lora_only policy requires scope=encoder")
        if multimodal:
            layer_groups = {}
            if scope in {"encoder", "both"}:
                layer_groups["encoder"] = (model.encoder.encoder.layers, "encoder.layers")
            if scope in {"decoder", "both", "decoder_cross_attention"}:
                layer_groups["decoder"] = (model.encoder.decoder.layers, "decoder.layers")
        else:
            layer_groups = {"encoder": (_layers(model), "encoder.layer" if model.modality == "text" else "layers")}
        targets = config.get("targets") or (["query", "value"] if model.modality == "text" else
                                             ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
        if not isinstance(targets, list) or not targets or any(not isinstance(target, str) for target in targets):
            raise ValueError("LoRA targets must be a nonempty list of module names")
        rank = config.get("rank", 8)
        alpha = float(config.get("alpha", 2 * rank))
        dropout = float(config.get("dropout", 0.05))
        desired = []
        for group, (layers, prefix) in layer_groups.items():
            indices = _layer_indices(len(layers), config.get("placement", "all"), config.get("num_layers"))
            selected_by_scope[group] = indices
            selected.extend(index for index in indices if index not in selected)
            for index in indices:
                layer = layers[index]
                count_before = len(desired)
                for relative, module in list(layer.named_modules()):
                    if scope == "decoder_cross_attention" and not relative.startswith("encoder_attn."):
                        continue
                    if relative and _matches(relative, targets) and isinstance(module, (nn.Linear, LoRALinear)):
                        name = f"{prefix}.{index}.{relative}"
                        desired.append((layer, relative, name, module))
                if len(desired) == count_before:
                    raise ValueError("No requested linear targets found in one or more selected layers")
        if existing and set(existing) != {name for _, _, name, _ in desired}:
            raise ValueError("Existing adapters use a different layer or target layout")
        for layer, relative, name, module in desired:
            if isinstance(module, LoRALinear):
                if (module.rank != rank or module.alpha != alpha
                        or module.dropout.p != dropout or module.forward_order != forward_order):
                    raise ValueError("Existing adapter hyperparameters differ")
                adapter = module
            else:
                adapter = LoRALinear(module, rank, alpha, dropout, forward_order=forward_order)
                parent_name, _, leaf = relative.rpartition(".")
                parent = layer.get_submodule(parent_name) if parent_name else layer
                setattr(parent, leaf, adapter)
            adapter.lora_A.requires_grad_(True)
            adapter.lora_B.requires_grad_(True)
            adapted_names.append(name)
        model.classifier.requires_grad_(policy == "lora_classifier")
    groups = parameter_groups(model)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if not trainable:
        raise ValueError("Update policy selected no trainable parameters")
    return {
        "policy": policy,
        "selected_layers": selected,
        "selected_layers_by_scope": selected_by_scope,
        "scope": scope,
        "adapter_modules": adapted_names,
        "forward_order": forward_order if adapted_names else None,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": trainable,
        "encoder_trainable_parameters": sum(parameter.numel() for parameter in groups["encoder"]),
        "head_trainable_parameters": sum(parameter.numel() for parameter in groups["head"]),
    }


def parameter_groups(model: Classifier) -> dict[str, list[nn.Parameter]]:
    """Disjoint trainable groups used by uniform or multiple-timescale updates."""
    return {
        "encoder": [parameter for parameter in model.encoder.parameters() if parameter.requires_grad],
        "head": [parameter for parameter in model.classifier.parameters() if parameter.requires_grad],
    }


def select_fixed_lora_scope(model: nn.Module, scope: str) -> dict:
    """Select adaptation parameters on an already injected, two-sided CAF model.

    ``encoder``, ``decoder`` and ``both`` train only existing LoRA A/B tensors
    on the named Whisper side(s). ``fusion_classifier`` trains exactly the two
    pooled-token cross-attention modules and ``cross_fusion_head``. Every scope
    freezes original Whisper weights, layer-mixture weights and attentive
    pooling. This is deliberately narrower than legacy ``classifier_only`` or
    ``lora_classifier``; neither legacy policy is changed by this API.

    First build the baseline with ``configure_updates`` using
    ``policy=lora_classifier, scope=both`` and its fixed adapter configuration;
    that baseline may train both adapters and all added head components. Load
    the matching checkpoint strictly before selecting one of these scopes.
    This function never injects, replaces, resizes or reinitializes an adapter.

    Validation happens before any mutation. A successful scope switch clears
    all pending gradients, including stale gradients on newly frozen tensors.
    Rebuild the optimizer from the newly trainable parameters and call
    ``model.train()`` before training so frozen-module modes are refreshed.
    """
    if not isinstance(scope, str) or scope not in FIXED_LORA_SCOPES:
        raise ValueError(f"Fixed LoRA scope must be one of {sorted(FIXED_LORA_SCOPES)}")
    if getattr(model, "architecture", None) != "mcivoice_caf":
        raise ValueError("Fixed LoRA scopes require an MCIVoice CAF model")

    prefixes = {side: f"encoder.{side}.layers." for side in ("encoder", "decoder")}
    adapters = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    by_side = {side: [] for side in prefixes}
    layout = []
    for name, adapter in sorted(adapters.items()):
        side = next((side for side, prefix in prefixes.items() if name.startswith(prefix)), None)
        if side is None:
            raise ValueError("Existing adapters must belong to Whisper encoder or decoder layers")
        index, separator, target = name[len(prefixes[side]):].partition(".")
        if not separator or not index.isdigit() or not target:
            raise ValueError("Existing adapter has an invalid Whisper layer path")
        by_side[side].append(name)
        layout.append({"module": name, "side": side, "layer": int(index), "target": target,
                       "rank": adapter.rank, "alpha": adapter.alpha, "dropout": adapter.dropout.p,
                       "forward_order": adapter.forward_order,
                       "in_features": adapter.in_features, "out_features": adapter.out_features})
    if not all(by_side.values()):
        raise ValueError("Fixed LoRA scopes require existing adapters on both encoder and decoder")

    fusion_names = ("classifier.cross_attn_enc_to_dec", "classifier.cross_attn_dec_to_enc",
                    "classifier.cross_fusion_head")
    fusion = {}
    for name in fusion_names:
        try:
            module = model.get_submodule(name)
        except (AttributeError, KeyError) as error:
            raise ValueError(f"Required CAF fusion/classifier module is absent: {name}") from error
        parameters = list(module.parameters())
        if not parameters:
            raise ValueError(f"Required CAF fusion/classifier module has no parameters: {name}")
        fusion[name] = parameters

    chosen_sides = ("encoder", "decoder") if scope == "both" else ((scope,) if scope in prefixes else ())
    trainable_adapters = [name for side in chosen_sides for name in by_side[side]]
    selected = [parameter for name in trainable_adapters
                for parameter in (adapters[name].lora_A, adapters[name].lora_B)]
    if scope == "fusion_classifier":
        selected = [parameter for parameters in fusion.values() for parameter in parameters]
    selected_ids = {id(parameter) for parameter in selected}
    named = list(model.named_parameters())
    trainable_names = sorted(name for name, parameter in named if id(parameter) in selected_ids)
    # Reject cross-component aliases instead of silently making a supposedly
    # frozen tensor trainable through another module's shared parameter.
    allowed_names = ({f"{name}.{part}" for name in trainable_adapters for part in ("lora_A", "lora_B")}
                     if scope != "fusion_classifier" else None)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        allowed = (name in allowed_names if allowed_names is not None else
                   any(name.startswith(prefix + ".") for prefix in fusion_names))
        if (id(parameter) in selected_ids) != allowed:
            raise ValueError("Selected parameters are aliased outside the requested fixed LoRA scope")
    if not selected_ids or not trainable_names:
        raise ValueError("Fixed LoRA scope selected no trainable parameters")

    for _, parameter in named:
        parameter.requires_grad_(id(parameter) in selected_ids)
        parameter.grad = None
    groups = parameter_groups(model)
    return {
        "policy": "fixed_lora_scope", "scope": scope,
        "adapter_modules": sorted(adapters),
        "trainable_adapter_modules": sorted(trainable_adapters),
        "adapter_layout": layout,
        "adapter_layout_sha256": hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "selected_layers_by_scope": {side: sorted({item["layer"] for item in layout if item["side"] == side})
                                     for side in chosen_sides},
        "trainable_parameter_names": trainable_names,
        "trainable_head_modules": list(fusion_names) if scope == "fusion_classifier" else [],
        "original_whisper_weights_trainable": False,
        "layer_mixture_and_attentive_pooling_trainable": False,
        "head_scope_semantics": "only bidirectional pooled cross-attention and cross_fusion_head; mixtures/pooling frozen",
        "total_parameters": sum(parameter.numel() for _, parameter in named),
        "trainable_parameters": sum(parameter.numel() for _, parameter in named if parameter.requires_grad),
        "encoder_trainable_parameters": sum(parameter.numel() for parameter in groups["encoder"]),
        "head_trainable_parameters": sum(parameter.numel() for parameter in groups["head"]),
        "optimizer_rebuild_required": True, "pending_gradients_cleared": True,
    }
