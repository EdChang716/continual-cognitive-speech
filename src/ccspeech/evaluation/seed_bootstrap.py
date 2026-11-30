"""Participant bootstrap of metrics averaged over the fixed three-seed panel.

Rows must already be aligned by participant identity within one language. The
same participant draw is applied to every fitted seed and comparison model;
seeds are neither pooled as extra people nor resampled as independent units.
"""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np

from .metrics import _inputs, classification_metrics

SEED_PANEL = (31, 42, 200)
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "auroc")


def _panel(labels, values, name: str) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    if not isinstance(values, dict) or set(values) != set(SEED_PANEL):
        raise ValueError(f"{name} must contain exactly seeds 31, 42 and 200")
    result = {}
    for model_seed in SEED_PANEL:
        labels, result[model_seed], _ = _inputs(labels, values[model_seed], num_classes=2)
    return labels, result


def paired_seed_bootstrap(labels, probabilities_by_seed: dict[int, np.ndarray],
                          reference_by_seed: dict[int, np.ndarray] | None = None, *,
                          n_bootstrap: int = 1000, confidence: float = .95,
                          seed: int = 42) -> dict:
    """Estimate the seed-mean metric, or seed-mean model-minus-reference change.

    Each unstratified resample draws N participants with replacement once and
    reuses those indices for all three fitted models and all three references.
    A replicate contributes to a metric only when that metric is defined for
    every required model. In particular, one-class AUROC draws are omitted,
    with their valid count reported; undefined values never become zero.

    This interval is conditional on these fitted seeds. Report across-seed
    sample standard deviation separately; it is not estimated by this function.
    """
    if (isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral)
            or n_bootstrap < 1):
        raise ValueError("n_bootstrap must be a positive integer")
    if isinstance(confidence, bool) or not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("bootstrap seed must be a nonnegative integer")
    labels, models = _panel(labels, probabilities_by_seed, "probabilities_by_seed")
    references = None
    if reference_by_seed is not None:
        _, references = _panel(labels, reference_by_seed, "reference_by_seed")

    def evaluate(indices: np.ndarray) -> dict[str, float | None]:
        metrics = [classification_metrics(labels[indices], models[s][indices], num_classes=2)
                   for s in SEED_PANEL]
        reference_metrics = ([classification_metrics(labels[indices], references[s][indices], num_classes=2)
                              for s in SEED_PANEL] if references is not None else None)
        result = {}
        for metric in METRICS:
            values = [row[metric] for row in metrics]
            baseline = [row[metric] for row in reference_metrics] if reference_metrics is not None else None
            if any(value is None for value in values) or (baseline is not None and any(value is None for value in baseline)):
                result[metric] = None
            else:
                changes = [value - old for value, old in zip(values, baseline)] if baseline is not None else values
                result[metric] = float(np.mean(changes))
        return result

    point = evaluate(np.arange(len(labels)))
    samples = {metric: [] for metric in METRICS}
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(labels), size=len(labels))
        for metric, value in evaluate(indices).items():
            if value is not None:
                samples[metric].append(value)
    quantiles = [(1 - confidence) / 2, 1 - (1 - confidence) / 2]
    intervals = {}
    for metric, values in samples.items():
        lower, upper = np.quantile(values, quantiles) if values else (None, None)
        intervals[metric] = {
            "estimate": point[metric], "lower": None if lower is None else float(lower),
            "upper": None if upper is None else float(upper), "valid_resamples": len(values),
        }
    return {
        "n_units": len(labels), "seed_panel": list(SEED_PANEL), "bootstrap_seed": int(seed),
        "n_bootstrap": int(n_bootstrap), "confidence": float(confidence), "paired": references is not None,
        "resampling_unit": "participant", "stratified": False,
        "estimand": "mean_seed_paired_difference" if references is not None else "mean_seed_metric",
        "difference_direction": "model_minus_reference" if references is not None else None,
        "limitation": ("Conditional on the fitted models for seeds 31, 42 and 200; intervals quantify "
                       "participant-sampling uncertainty, not uncertainty from new training seeds or training samples."),
        "intervals": intervals,
    }
