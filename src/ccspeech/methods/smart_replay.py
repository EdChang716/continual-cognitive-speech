"""Adaptive Smart Replay allocation controller (speech v2 full-pass adaptation).

Source: Chen, Yu and King, "Smart Replay: Adaptive Scheduling of Memory
Rehearsal for Computational Resource-Aware Incremental Learning", CVPR 2026,
Algorithm 1 and Eqs. 17-20. No official code was located; this ports the
project's historical paper-based controller
(``references/smart_replay/historical_controller.py``) with these declared,
protocol-level adaptations (``speech_vast_v2_20261130_r4``):

* Logical batch ``b=4`` current+memory windows per optimizer update; at least
  one current window per update, so the realised replay fraction is at most
  3/4. Lambda itself is clipped to ``[0, maximum_replay_fraction]`` to avoid
  controller wind-up above an unreachable allocation.
* Training stops after the SAME prescribed current-example budget as every
  other method (full passes over the ordered current stream), so the number of
  optimizer updates varies. The historical ``exp(delta_rho (r-R)/R)`` time
  weight therefore uses current-stream progress:
  ``w = exp(delta_rho * (consumed_current / prescribed_current - 1))``.
* ``kappa = step_anchor * gamma * (current_lr / initial_lr)`` (AdamW
  conversion of the SGD step in Eq. 19), updated every ``interval`` optimizer
  updates. Gradient signals are the separate current / memory mean-CE
  gradients of the final classification layer; interval statistics average
  only updates where the respective parts were present and reset after each
  controller step. Allocation uses seeded stochastic rounding of
  ``lambda * b``; this RNG is private and resumable.
* The training objective is one unweighted joint mean CE over all current and
  replay windows of the update (no replay-CE coefficient, no DER term).

This is intentionally separate from the legacy ``smart_er`` within-buffer
retrieval heuristic in ``methods/memory.py``.
"""
from __future__ import annotations

import math
import random

import torch

CITATION = ("Chen, Yu, King. Smart Replay: Adaptive Scheduling of Memory Rehearsal for "
            "Computational Resource-Aware Incremental Learning. CVPR 2026 (Alg. 1, Eqs. 17-20); "
            "paper-based port, no official code located")
REQUIRED = ("gamma", "delta_rho", "controller_interval", "initial_replay_fraction", "step_anchor",
            "logical_batch_size", "minimum_current_examples_per_update", "maximum_replay_fraction")


def time_weight(consumed: int, prescribed: int, delta_rho: float) -> float:
    if prescribed < 1 or consumed < 0:
        raise ValueError("Invalid Smart progress counts")
    return math.exp(delta_rho * (consumed / prescribed - 1.0))


def lambda_step(previous: float, g_memory: float, g_current: float, cosine: float,
                weight: float, kappa: float, maximum: float) -> float:
    """Eq. 19 with the declared clip to ``[0, maximum]``."""
    ratio = g_memory / g_current
    q = weight * ratio ** 2 + (1 - weight) * ratio * cosine - 1.0
    return float(min(maximum, max(0.0, previous + kappa * q)))


class AdaptiveSmartController:
    def __init__(self, settings: dict, prescribed_current: int, seed: int):
        missing = [key for key in REQUIRED if key not in settings]
        if missing:
            raise ValueError(f"Smart controller settings missing: {missing}")
        unknown = set(settings) - set(REQUIRED)
        if unknown:
            raise ValueError(f"Unknown Smart controller settings: {sorted(unknown)}")
        self.settings = dict(settings)
        self.batch = settings["logical_batch_size"]
        self.minimum_current = settings["minimum_current_examples_per_update"]
        self.maximum = float(settings["maximum_replay_fraction"])
        self.interval = settings["controller_interval"]
        if (type(self.batch) is not int or self.batch < 2 or type(self.minimum_current) is not int
                or not 1 <= self.minimum_current < self.batch or type(self.interval) is not int
                or self.interval < 1):
            raise ValueError("Invalid Smart logical batch, minimum current count or interval")
        if not 0 <= self.maximum <= (self.batch - self.minimum_current) / self.batch:
            raise ValueError("maximum_replay_fraction exceeds the minimum-current constraint")
        if not 0 <= settings["initial_replay_fraction"] <= self.maximum:
            raise ValueError("initial_replay_fraction must lie within the replay cap")
        if type(prescribed_current) is not int or prescribed_current < 1:
            raise ValueError("prescribed current-example budget must be positive")
        self.prescribed = prescribed_current
        self.lam = float(settings["initial_replay_fraction"])
        self.rng = random.Random(seed)
        self.updates = 0
        self.norms_memory: list[float] = []
        self.norms_current: list[float] = []
        self.cosines: list[float] = []
        self.trajectory = [{"update": 0, "lambda": self.lam, "event": "init"}]
        self.realised = {"current": 0, "replay": 0, "updates": 0, "skipped_controller_steps": 0,
                         "controller_steps": 0}

    def allocate(self, current_available: int, memory_size: int) -> tuple[int, int]:
        """Return (current, replay) counts for the next logical batch."""
        if current_available < 1:
            raise ValueError("Smart allocation requires remaining current examples")
        value = self.lam * self.batch
        lower = math.floor(value)
        replay = lower + (1 if self.rng.random() < value - lower else 0)
        replay = min(replay, self.batch - self.minimum_current, memory_size)
        current = min(self.batch - replay, current_available)
        return current, replay

    def observe(self, g_current: torch.Tensor | None, g_memory: torch.Tensor | None) -> None:
        if g_current is not None:
            self.norms_current.append(float(g_current.norm()))
        if g_memory is not None:
            self.norms_memory.append(float(g_memory.norm()))
        if g_current is not None and g_memory is not None:
            denominator = float(g_current.norm()) * float(g_memory.norm())
            if denominator > 0:
                self.cosines.append(float(torch.dot(g_current, g_memory)) / denominator)

    def after_update(self, current: int, replay: int, consumed_current: int, lr_ratio: float) -> dict | None:
        self.updates += 1
        self.realised["current"] += current
        self.realised["replay"] += replay
        self.realised["updates"] += 1
        if self.updates % self.interval:
            return None
        record = {"update": self.updates, "lambda_prev": self.lam, "consumed_current": consumed_current,
                  "n_current": len(self.norms_current), "n_memory": len(self.norms_memory),
                  "n_cos": len(self.cosines)}
        current_mean = sum(self.norms_current) / len(self.norms_current) if self.norms_current else 0.0
        if self.norms_memory and self.norms_current and current_mean > 0:
            memory_mean = sum(self.norms_memory) / len(self.norms_memory)
            cosine = sum(self.cosines) / len(self.cosines) if self.cosines else 0.0
            weight = time_weight(consumed_current, self.prescribed, self.settings["delta_rho"])
            kappa = self.settings["step_anchor"] * self.settings["gamma"] * lr_ratio
            self.lam = lambda_step(self.lam, memory_mean, current_mean, cosine, weight, kappa, self.maximum)
            record.update(g_memory=memory_mean, g_current=current_mean, cosine=cosine, weight=weight,
                          kappa=kappa, event="update")
            self.realised["controller_steps"] += 1
        else:
            record["event"] = "skipped_missing_statistics"
            self.realised["skipped_controller_steps"] += 1
        record["lambda"] = self.lam
        self.trajectory.append(record)
        self.norms_memory, self.norms_current, self.cosines = [], [], []
        return record

    def state_dict(self) -> dict:
        return {"settings": dict(self.settings), "prescribed": self.prescribed, "lambda": self.lam,
                "rng_state": self.rng.getstate(), "updates": self.updates,
                "norms_memory": list(self.norms_memory), "norms_current": list(self.norms_current),
                "cosines": list(self.cosines), "trajectory": [dict(item) for item in self.trajectory],
                "realised": dict(self.realised)}

    def load_state_dict(self, state: dict) -> None:
        if state["settings"] != self.settings or state["prescribed"] != self.prescribed:
            raise ValueError("Checkpoint Smart controller settings differ")
        self.lam = float(state["lambda"])
        self.rng.setstate(state["rng_state"])
        self.updates = int(state["updates"])
        self.norms_memory = list(state["norms_memory"])
        self.norms_current = list(state["norms_current"])
        self.cosines = list(state["cosines"])
        self.trajectory = [dict(item) for item in state["trajectory"]]
        self.realised = dict(state["realised"])


def final_layer(model) -> torch.nn.Module:
    """The final classification Linear used for Smart gradient signals."""
    head = model.classifier
    if hasattr(head, "cross_fusion_head"):
        head = head.cross_fusion_head[-1]
    if not isinstance(head, torch.nn.Linear):
        raise ValueError("Smart controller requires a final linear classification layer")
    return head


def flat_gradient(layer: torch.nn.Module) -> torch.Tensor | None:
    parts = [p.grad.detach().flatten().float().clone() for p in layer.parameters() if p.grad is not None]
    if not parts:
        return None
    return torch.cat(parts)
