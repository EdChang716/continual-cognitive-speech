"""Explicit fast-head/slow-encoder optimizer schedules and step accounting."""
from __future__ import annotations

import torch


class TimescaleOptimizer:
    """Average slow-group gradients over k batches; update the fast group each batch.

    This is an update-frequency ablation inspired by multiple timescales. It is
    not an implementation of Nested Learning's full HOPE architecture. A final
    incomplete slow accumulation is flushed using its actual batch count.
    """

    def __init__(self, fast_parameters, slow_parameters, *, lr: float = 3e-5,
                 slow_lr: float | None = None, slow_interval: int = 1,
                 head_interval: int = 1, weight_decay: float = 0.0,
                 max_grad_norm: float | None = 1.0, clip_scope: str = "group"):
        self.fast_parameters = [p for p in fast_parameters if p.requires_grad]
        self.slow_parameters = [p for p in slow_parameters if p.requires_grad]
        if any(value < 1 or int(value) != value for value in (slow_interval, head_interval)):
            raise ValueError("Update intervals must be positive integers")
        if not self.fast_parameters and not self.slow_parameters:
            raise ValueError("No trainable parameters")
        if {id(p) for p in self.fast_parameters} & {id(p) for p in self.slow_parameters}:
            raise ValueError("Fast and slow parameter groups overlap")
        if clip_scope not in {"group", "global"}:
            raise ValueError("clip_scope must be group or global")
        if clip_scope == "global" and (slow_interval != 1 or head_interval != 1):
            raise ValueError("Global gradient clipping requires one common update per batch")
        # "global" clips ONE norm over every trainable parameter (ordinary
        # single-optimizer semantics); "group" is the legacy per-group clip.
        self.clip_scope = clip_scope
        self.slow_interval = int(slow_interval)
        self.head_interval = int(head_interval)
        self.max_grad_norm = max_grad_norm
        self.fast = torch.optim.AdamW(self.fast_parameters, lr=lr, weight_decay=weight_decay) if self.fast_parameters else None
        self.slow = torch.optim.AdamW(self.slow_parameters, lr=slow_lr if slow_lr is not None else lr,
                                     weight_decay=weight_decay) if self.slow_parameters else None
        self.pending = [None for _ in self.slow_parameters]
        self.pending_fast = [None for _ in self.fast_parameters]
        self.pending_batches = 0
        self.pending_fast_batches = 0
        self.fast_steps = self.slow_steps = self.batches = 0
        self.initial_lrs = [[group["lr"] for group in optimizer.param_groups]
                            if optimizer is not None else None for optimizer in (self.fast, self.slow)]
        self.lr_factor = 1.0
        self.grad_norm_max = 0.0
        self.grad_norm_last = None
        self.grad_norm_sum = 0.0

    def set_lr_factor(self, factor: float) -> None:
        """Apply a schedule multiplier to the initial LR of every group."""
        if not factor > 0:
            raise ValueError("Learning-rate factor must be positive")
        self.lr_factor = float(factor)
        for optimizer, initial in zip((self.fast, self.slow), self.initial_lrs):
            if optimizer is not None:
                for group, value in zip(optimizer.param_groups, initial):
                    group["lr"] = value * self.lr_factor

    def current_lr(self) -> float:
        owner = self.fast if self.fast is not None else self.slow
        return float(owner.param_groups[0]["lr"])

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in (self.fast, self.slow):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.batches += 1
        if self.clip_scope == "global":
            parameters = self.fast_parameters + self.slow_parameters
            norm = torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm if self.max_grad_norm is not None
                                                  else float("inf"))
            norm = float(norm)
            if not torch.isfinite(torch.tensor(norm)):
                raise FloatingPointError("Nonfinite gradient norm; refusing the optimizer step")
            self.grad_norm_last = norm
            self.grad_norm_max = max(self.grad_norm_max, norm)
            self.grad_norm_sum += norm
            for optimizer in (self.fast, self.slow):
                if optimizer is not None:
                    optimizer.step()
            if self.fast is not None:
                self.fast_steps += 1
            if self.slow is not None:
                self.slow_steps += 1
            return
        if self.fast is not None:
            for i, parameter in enumerate(self.fast_parameters):
                if parameter.grad is not None:
                    gradient = parameter.grad.detach()
                    if self.pending_fast[i] is None:
                        self.pending_fast[i] = gradient.clone()
                    else:
                        self.pending_fast[i].add_(gradient)
            self.pending_fast_batches += 1
            if self.pending_fast_batches == self.head_interval:
                self._flush_group("fast")
        if self.slow is not None:
            for i, parameter in enumerate(self.slow_parameters):
                if parameter.grad is not None:
                    gradient = parameter.grad.detach()
                    if self.pending[i] is None:
                        self.pending[i] = gradient.clone()
                    else:
                        self.pending[i].add_(gradient)
            self.pending_batches += 1
            if self.pending_batches == self.slow_interval:
                self._flush_group("slow")

    def flush(self) -> None:
        self._flush_group("fast")
        self._flush_group("slow")

    def _flush_group(self, group: str) -> None:
        fast = group == "fast"
        count = self.pending_fast_batches if fast else self.pending_batches
        if not count:
            return
        parameters = self.fast_parameters if fast else self.slow_parameters
        gradients = self.pending_fast if fast else self.pending
        optimizer = self.fast if fast else self.slow
        for parameter, pending in zip(parameters, gradients):
            parameter.grad = None if pending is None else pending.div(count)
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
        optimizer.step()
        if fast:
            self.fast_steps += 1
            self.pending_fast = [None for _ in self.fast_parameters]
            self.pending_fast_batches = 0
        else:
            self.slow_steps += 1
            self.pending = [None for _ in self.slow_parameters]
            self.pending_batches = 0

    def statistics(self) -> dict:
        return {"gradient_batches": self.batches, "fast_optimizer_steps": self.fast_steps,
                "slow_optimizer_steps": self.slow_steps, "slow_interval": self.slow_interval,
                "head_interval": self.head_interval, "pending_slow_batches": self.pending_batches,
                "pending_fast_batches": self.pending_fast_batches, "clip_scope": self.clip_scope,
                "lr_factor": self.lr_factor, "grad_norm_max": self.grad_norm_max,
                "grad_norm_last": self.grad_norm_last, "grad_norm_sum": self.grad_norm_sum}

    def state_dict(self) -> dict:
        return {"fast": self.fast.state_dict() if self.fast is not None else None,
                "slow": self.slow.state_dict() if self.slow is not None else None,
                "pending": [None if g is None else g.detach().cpu().clone() for g in self.pending],
                "pending_fast": [None if g is None else g.detach().cpu().clone() for g in self.pending_fast],
                "pending_batches": self.pending_batches, **self.statistics()}

    def load_state_dict(self, state: dict) -> None:
        if state.get("clip_scope", "group") != self.clip_scope:
            raise ValueError("Checkpoint gradient clipping scope differs")
        if (state["slow_interval"] != self.slow_interval or state["head_interval"] != self.head_interval
                or len(state["pending"]) != len(self.slow_parameters)
                or len(state["pending_fast"]) != len(self.fast_parameters)):
            raise ValueError("Checkpoint optimizer grouping or interval differs")
        for key in ("fast", "slow"):
            optimizer = getattr(self, key)
            if (optimizer is None) != (state[key] is None):
                raise ValueError("Checkpoint optimizer groups differ")
            if optimizer is not None:
                optimizer.load_state_dict(state[key])
        self.pending = [None if g is None else g.to(device=p.device, dtype=p.dtype).clone()
                        for g, p in zip(state["pending"], self.slow_parameters)]
        self.pending_batches = int(state["pending_batches"])
        self.pending_fast = [None if g is None else g.to(device=p.device, dtype=p.dtype).clone()
                             for g, p in zip(state["pending_fast"], self.fast_parameters)]
        self.pending_fast_batches = int(state["pending_fast_batches"])
        self.batches = int(state["gradient_batches"])
        self.fast_steps = int(state["fast_optimizer_steps"])
        self.slow_steps = int(state["slow_optimizer_steps"])
        # Optimizer state_dict already restores each group's scheduled LR.
        self.lr_factor = float(state.get("lr_factor", 1.0))
        self.grad_norm_max = float(state.get("grad_norm_max", 0.0))
        self.grad_norm_last = state.get("grad_norm_last")
        self.grad_norm_sum = float(state.get("grad_norm_sum", 0.0))
