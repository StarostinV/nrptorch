"""Local exploration kernels.

An explorer updates a flat batch of (state, slot-parameter) rows at fixed
temperatures. Randomness is drawn by ``draw`` and consumed by the pure
``kernel`` so the kernel can be tested with supplied random tensors.
"""

from __future__ import annotations

from typing import Sequence, Union

import torch
from torch import Tensor

from .paths import GeometricPath


def rwm_kernel(path: GeometricPath, x: Tensor, log_q: Tensor, score: Tensor, beta: Tensor,
               step: Tensor, precond_diag: Tensor, z: Tensor, log_u: Tensor, group=None):
    """Symmetric Gaussian random-walk Metropolis step.

    x (N,D), log_q/score/beta/step/log_u (N,), precond_diag/z (N,D).
    Proposal y = x + step * sqrt(precond_diag) * z. Accept iff
    log_u < min(0, ell(y) - ell(x)). A proposal with ell(y) = -inf is
    rejected; NaN/+inf proposals are rejected and flagged.
    Returns (x, log_q, score, accept (N,) bool, nonfinite (N,) bool).
    """
    N, D = x.shape
    for name, t, shp in (("log_q", log_q, (N,)), ("score", score, (N,)), ("beta", beta, (N,)),
                         ("step", step, (N,)), ("log_u", log_u, (N,)),
                         ("precond_diag", precond_diag, (N, D)), ("z", z, (N, D))):
        if t.shape != shp:
            raise ValueError(f"rwm_kernel: {name} has shape {tuple(t.shape)}, expected {shp}")
    y = x + step[:, None] * precond_diag.sqrt() * z
    lq_y, s_y = path.components(y, group)
    ell_x = path.tempered(log_q, score, beta)
    ell_y = path.tempered(lq_y, s_y, beta)
    nonfinite = torch.isnan(ell_y) | (ell_y == float("inf"))
    log_r = torch.where(nonfinite, torch.full_like(ell_y, float("-inf")), ell_y - ell_x)
    accept = log_u < log_r.clamp(max=0.0)
    x = torch.where(accept[:, None], y, x)
    log_q = torch.where(accept, lq_y, log_q)
    score = torch.where(accept, s_y, score)
    return x, log_q, score, accept, nonfinite


class RandomWalkMH:
    """Batched Gaussian RWM. ``step_size`` is a scalar or a length-K sequence."""

    name = "rwm"

    def __init__(self, step_size: Union[float, Sequence[float], Tensor] = 0.1):
        self.step_size = step_size

    def initial_step_size(self, K: int, device, dtype) -> Tensor:
        s = self.step_size
        s = (s.detach() if isinstance(s, Tensor) else torch.as_tensor(s, dtype=torch.float64))
        s = s.to(device=device, dtype=dtype)
        if s.dim() == 0:
            s = s.expand(K).clone()
        if s.shape != (K,):
            raise ValueError(f"step_size must be scalar or shape ({K},), got {tuple(s.shape)}")
        if not (s > 0).all():
            raise ValueError("step sizes must be positive")
        return s

    def draw(self, N: int, D: int, generator: torch.Generator, device, dtype):
        z = torch.randn(N, D, generator=generator, device=device, dtype=dtype)
        log_u = torch.log(torch.rand(N, generator=generator, device=device, dtype=dtype))
        return z, log_u

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None):
        z, log_u = rand
        return rwm_kernel(path, x, log_q, score, beta, step, precond_diag, z, log_u, group)
