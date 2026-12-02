"""Annealing paths.

Geometric path: ell_beta(x) = log_q(x) + beta * s(x), with s = log_p - log_q.

Conventions enforced here:
* user density functions map (N, D) -> (N,) exactly; anything else raises.
* beta = 0 returns log_q exactly (never 0 * (-inf)).
* where log_q(x) = -inf the tempered density is -inf for every beta: the
  contract requires the reference to cover the target support, so a state
  outside the reference support has zero mass at every temperature.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor

LogDensity = Callable[[Tensor], Tensor]
Sampler = Callable[..., Tensor]


class ShapeError(ValueError):
    pass


def _check_density_output(name: str, out: Tensor, x: Tensor) -> Tensor:
    if not isinstance(out, Tensor):
        raise TypeError(f"{name} must return a torch.Tensor, got {type(out)}")
    if out.shape != x.shape[:1]:
        raise ShapeError(
            f"{name} must map ({x.shape[0]}, D) -> ({x.shape[0]},); got output shape "
            f"{tuple(out.shape)} for input {tuple(x.shape)}")
    if out.device != x.device:
        raise ShapeError(f"{name} returned a tensor on {out.device}, input was on {x.device}")
    if out.dtype != x.dtype:
        out = out.to(x.dtype)
    return out


class GeometricPath:
    """Geometric annealing path between a normalized reference and a target.

    Exactly one of ``log_likelihood`` (score supplied directly: the Bayesian
    case with the prior as reference, avoids cancellation) or ``log_target``
    (score = log_target - log_reference) must be given.

    ``sample_reference(n, *, generator, device, dtype)`` must return exact
    independent draws of shape (n, D) using the supplied ``torch.Generator``.
    """

    def __init__(
        self,
        log_reference: LogDensity,
        sample_reference: Sampler,
        log_likelihood: Optional[LogDensity] = None,
        log_target: Optional[LogDensity] = None,
    ):
        if (log_likelihood is None) == (log_target is None):
            raise ValueError("pass exactly one of log_likelihood or log_target")
        self._log_reference = log_reference
        self._sample_reference = sample_reference
        self._log_likelihood = log_likelihood
        self._log_target = log_target

    def sample_reference(self, n: int, *, generator: torch.Generator, device, dtype) -> Tensor:
        x = self._sample_reference(n, generator=generator, device=device, dtype=dtype)
        if not isinstance(x, Tensor) or x.dim() != 2 or x.shape[0] != n:
            raise ShapeError(f"sample_reference({n}) must return shape ({n}, D); got "
                             f"{getattr(x, 'shape', type(x))}")
        dev = torch.device(device)
        if x.dtype != dtype or x.device.type != dev.type or (
                dev.type != "cpu" and dev.index is not None and x.device.index != dev.index):
            raise ShapeError(f"sample_reference returned {x.dtype}/{x.device}, "
                             f"expected {dtype}/{device}")
        return x

    def components(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(N, D) -> (log_q, score), each (N,). score = -inf where log_q = -inf."""
        if x.dim() != 2:
            raise ShapeError(f"components expects (N, D), got {tuple(x.shape)}")
        log_q = _check_density_output("log_reference", self._log_reference(x), x)
        if self._log_likelihood is not None:
            score = _check_density_output("log_likelihood", self._log_likelihood(x), x)
        else:
            log_p = _check_density_output("log_target", self._log_target(x), x)
            score = log_p - log_q
        neg_inf = torch.full_like(score, float("-inf"))
        score = torch.where(log_q == float("-inf"), neg_inf, score)
        return log_q, score

    @staticmethod
    def tempered(log_q: Tensor, score: Tensor, beta: Tensor) -> Tensor:
        """ell_beta = log_q + beta * score with explicit beta = 0 and q = 0 handling."""
        beta = torch.as_tensor(beta, dtype=log_q.dtype, device=log_q.device)
        safe_score = torch.where(beta == 0, torch.zeros_like(score), score)
        ell = log_q + beta * safe_score
        return torch.where(log_q == float("-inf"), torch.full_like(ell, float("-inf")), ell)


class DiagNormalReference:
    """Independent normal reference N(loc, diag(scale^2)) with generator-aware sampling."""

    def __init__(self, loc, scale):
        loc = torch.as_tensor(loc)
        scale = torch.as_tensor(scale)
        loc, scale = torch.broadcast_tensors(loc, scale)
        if loc.dim() != 1:
            raise ShapeError("loc/scale must broadcast to shape (D,)")
        if not (scale > 0).all():
            raise ValueError("scale must be positive")
        self.loc, self.scale = loc, scale
        self.dim = loc.shape[0]

    def log_prob(self, x: Tensor) -> Tensor:
        loc = self.loc.to(x)
        scale = self.scale.to(x)
        z = (x - loc) / scale
        return (-0.5 * z.pow(2) - torch.log(scale)).sum(-1) - 0.5 * self.dim * torch.log(
            torch.tensor(2 * torch.pi, dtype=x.dtype, device=x.device))

    def sample(self, n: int, *, generator, device, dtype) -> Tensor:
        z = torch.randn(n, self.dim, generator=generator, device=device, dtype=dtype)
        return self.loc.to(device=device, dtype=dtype) + self.scale.to(device=device, dtype=dtype) * z
