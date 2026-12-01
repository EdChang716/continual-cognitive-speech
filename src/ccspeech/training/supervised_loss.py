"""Explicit supervised objectives resolved from training records only.

The MCIVoice reference (80c2bfae, trainer.py) uses unweighted focal loss
``mean((1 - exp(-CE)) ** gamma * CE)`` and inverse-frequency weighted CE.
Its CE weights are N / (C * count), with PyTorch's target-weight-sum mean
reduction. Counts here are over the supplied training records (speech windows),
not participants, minibatches, validation records, or replay memory.

Unlike the reference's count.clamp(min=1), inverse weighting rejects an absent
training class. This explicit input check avoids silently accepting a broken
training split; it does not change the formula when every class is present.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F


def resolve_loss_metadata(loss_config: dict | None, train_records, *, num_classes: int) -> dict:
    """Validate a loss specification and return JSON-safe resolved settings.

    Supported configurations are ``{type: cross_entropy}`` (the legacy default),
    ``{type: cross_entropy, class_weighting: inverse_frequency}``, and
    ``{type: focal, gamma: 2.0}``. Explicit weights and weighted focal are not
    accepted. The only data argument is a nonempty, labeled TRAIN stream.
    """
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("Supervised loss requires an explicit num_classes >= 2")
    if loss_config is not None and not isinstance(loss_config, dict):
        raise ValueError("training.loss must be a dictionary")
    settings = dict(loss_config or {})
    kind = settings.get("type", "cross_entropy")
    if kind not in {"cross_entropy", "focal"}:
        raise ValueError("training.loss.type must be cross_entropy or focal")
    allowed = {"type", "class_weighting"} if kind == "cross_entropy" else {"type", "gamma"}
    if set(settings) - allowed:
        raise ValueError(f"Unsupported training.loss fields for {kind}")
    weighting = settings.get("class_weighting", "none")
    if weighting not in {"none", "inverse_frequency"}:
        raise ValueError("class_weighting must be none or inverse_frequency")
    gamma = settings.get("gamma", 2.0) if kind == "focal" else None
    if gamma is not None and (type(gamma) not in {int, float} or not math.isfinite(gamma) or gamma < 0):
        raise ValueError("Focal gamma must be finite and nonnegative")

    counts = [0] * num_classes
    for record in train_records:
        if record.get("split") != "train" or record.get("label") is None:
            raise ValueError("Loss statistics require only labeled training records")
        label = record["label"]
        if isinstance(label, str) and label.isdecimal():
            label = int(label)
        if isinstance(label, bool) or not isinstance(label, Integral) or not 0 <= label < num_classes:
            raise ValueError("Training labels must be integer class indices within num_classes")
        counts[int(label)] += 1
    total = sum(counts)
    if not total:
        raise ValueError("Loss statistics require nonempty training records")
    weights = None
    if weighting == "inverse_frequency":
        if min(counts) == 0:
            raise ValueError("Inverse-frequency CE requires every class in the training records")
        # Preserve the reference's float32 weight computation, including its
        # scale. CE normalizes by the target weights present in each batch.
        weights = (total / (num_classes * torch.tensor(counts, dtype=torch.float32))).tolist()
    return {
        "schema_version": 1, "type": kind, "num_classes": num_classes,
        "class_weighting": weighting, "class_weights": weights,
        "gamma": float(gamma) if gamma is not None else None,
        "reduction": "target_weight_sum_mean" if weights is not None else "mean",
        "label_smoothing": 0.0,
        "training_class_counts": counts, "training_records": total,
        "counts_source": "train_records_only", "count_unit": "training_record",
        "absent_class_policy": "reject" if weights is not None else "allowed",
    }


class SupervisedLoss(nn.Module):
    """A fixed objective; call ``to(device)`` with the training model.

    Keep float32 weights under autocast, as in MCIVoice. Casting weights to the
    bfloat16 logits before cross-entropy would round them unnecessarily.
    """

    def __init__(self, metadata: dict):
        super().__init__()
        self._metadata = deepcopy(metadata)
        weights = metadata["class_weights"]
        self.register_buffer("class_weights", None if weights is None else torch.tensor(weights, dtype=torch.float32))

    @property
    def metadata(self) -> dict:
        return deepcopy(self._metadata)

    @property
    def is_legacy_cross_entropy(self) -> bool:
        return self._metadata["type"] == "cross_entropy" and self.class_weights is None

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != self._metadata["num_classes"]:
            raise ValueError("Logit class dimension differs from resolved supervised loss")
        if self._metadata["type"] == "focal":
            ce = F.cross_entropy(logits, labels, reduction="none")
            return ((1 - torch.exp(-ce)) ** self._metadata["gamma"] * ce).mean()
        if self.class_weights is None:
            # Intentionally identical to the pre-existing r4 loss call.
            return F.cross_entropy(logits, labels)
        return F.cross_entropy(logits, labels, weight=self.class_weights)
