"""Smart Replay (priority insertion R26-SMART, 2026-10-06), ER-compatible formulation, from the paper (no official
code located).

Source: Chen, Yu, King, "Smart Replay: Adaptive Scheduling of Memory Rehearsal for Computational Resource-Aware
Incremental Learning", CVPR 2026 (open-access PDF): Sec. 4.1 (B_r = B^M u B^D, |B^M| = lambda_r b),
Sec. 4.3 Eq. 9-16, Sec. 4.4 Eq. 17-20 + Algorithm 1, Sec. 5.1 (ER learner, top-layer gradients only, z = 50,
gamma = 1, limited memory delta = 0.1: tau = 0.2, Delta rho = 2.0), App. A (ER: task and memory samples treated
equally in one joint loss).

Scheduler (Algorithm 1): lambda_0 = tau; at steps r = z, 2z, ...:
  |g^O| = mean_{j in [r-z, r-1]} ||grad_top L(theta_j; B^O_j)||, O in {M, D}            (Eq. 17)
  cos   = mean_j cos(grad_top L(B^M_j), grad_top L(B^D_j))                                 (Eq. 18)
  w     = exp(Delta rho (r - R) / R)                                                       (Eq. 20)
  lambda_r = lambda_{r-1} + kappa_r [ w |g^M|^2/|g^D|^2 + (1 - w) |g^M|/|g^D| cos - 1 ]  (Eq. 19)
Declared resolutions (paper silent / no code): kappa_r = eta_src * gamma * (lr_r / lr_0) with eta_src = 0.01
(the source's Domain-IL learning rate; Eq. 19 multiplies the bracket by the SGD step eta, our optimizer is AdamW);
lambda clipped to [0, 1]; interval statistics average only the steps where the source part was present (norms) or
both parts were present (cosine); no update when either norm average is unavailable or |g^D| = 0; statistics reset
after each update; |B^M| = stochastic rounding of lambda b (seeded), realised ratios recorded.
"""
from __future__ import annotations

import math

import numpy as np
import torch

SOURCE = {"paper": "CVPR 2026 open-access PDF (Chen, Yu, King)", "code": "not located (paper, CVF page, GitHub "
          "search 2026-10-06)", "sections": ["Sec. 4.1", "Eq. 17-20", "Algorithm 1", "Sec. 5.1", "App. A"]}
CONFIG = {"z": 50, "gamma": 1.0, "tau": 0.2, "delta_rho": 2.0, "eta_src": 0.01, "b": 4, "retention_fraction": 0.10}


def weight_ratio(r: int, R: int, delta_rho: float) -> float:
    return math.exp(delta_rho * (r - R) / R)


def lambda_step(lam_prev: float, gM: float, gD: float, cos: float, w: float, kappa: float) -> float:
    q = w * gM ** 2 / gD ** 2 + (1 - w) * (gM / gD) * cos - 1.0
    return float(min(1.0, max(0.0, lam_prev + kappa * q)))


def q_value(lam: float, lam_prev: float, gM: float, gD: float, cos: float, w: float, eta: float, gamma_r: float,
            eps: float) -> float:
    """Eq. 16 (terms independent of lambda omitted): eta gamma_r lambda [..] - eps (lambda - lambda_prev)^2."""
    return eta * gamma_r * lam * (w * gM ** 2 / gD ** 2 + (1 - w) * gM / gD * cos - 1) - eps * (lam - lam_prev) ** 2


class SmartScheduler:
    def __init__(self, cfg: dict, R: int, enabled: bool = True, fixed_lambda: float | None = None):
        self.cfg, self.R, self.enabled = cfg, int(R), enabled
        self.lam = float(cfg["tau"] if fixed_lambda is None else fixed_lambda)
        self.reset_stats()
        self.trajectory = [{"r": 0, "lambda": self.lam, "event": "init"}]

    def reset_stats(self):
        self.nM, self.nD, self.cos = [], [], []

    def observe(self, gM: torch.Tensor | None, gD: torch.Tensor | None):
        if gM is not None:
            self.nM.append(float(gM.norm()))
        if gD is not None:
            self.nD.append(float(gD.norm()))
        if gM is not None and gD is not None:
            den = float(gM.norm()) * float(gD.norm())
            if den > 0:
                self.cos.append(float(torch.dot(gM, gD)) / den)

    def maybe_update(self, r: int, lr_factor: float) -> dict | None:
        if not self.enabled or r == 0 or r % self.cfg["z"] != 0:
            return None
        rec = {"r": r, "lambda_prev": self.lam, "n_M": len(self.nM), "n_D": len(self.nD), "n_cos": len(self.cos)}
        if self.nM and self.nD and np.mean(self.nD) > 0:
            gM, gD = float(np.mean(self.nM)), float(np.mean(self.nD))
            cos = float(np.mean(self.cos)) if self.cos else 0.0
            w = weight_ratio(r, self.R, self.cfg["delta_rho"])
            kappa = self.cfg["eta_src"] * self.cfg["gamma"] * lr_factor
            self.lam = lambda_step(self.lam, gM, gD, cos, w, kappa)
            rec.update(gM=gM, gD=gD, cos=cos, w=w, kappa=kappa, event="update")
        else:
            rec.update(event="skipped_missing_statistics")
        rec["lambda"] = self.lam
        self.trajectory.append(rec)
        self.reset_stats()
        return rec

    def split(self, b: int, rng: np.random.Generator) -> int:
        """|B^M| = stochastic rounding of lambda b."""
        x = self.lam * b
        lo = math.floor(x)
        return int(min(b, lo + (1 if rng.random() < x - lo else 0)))
