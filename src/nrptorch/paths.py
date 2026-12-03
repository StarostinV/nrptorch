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

import math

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

    ``grouped=True``: the target depends on a slot-parameter group (e.g. one
    dataset per group), and ``log_likelihood`` / ``log_target`` are called as
    ``f(x, group)`` with ``group`` an (N,) int64 tensor giving each row's group.
    The reference is shared by all groups and is called as ``log_reference(x)``.
    """

    def __init__(
        self,
        log_reference: LogDensity,
        sample_reference: Sampler,
        log_likelihood: Optional[LogDensity] = None,
        log_target: Optional[LogDensity] = None,
        grouped: bool = False,
        grad_chunk: Optional[int] = None,
    ):
        if (log_likelihood is None) == (log_target is None):
            raise ValueError("pass exactly one of log_likelihood or log_target")
        self.grouped = grouped
        # gradient explorers evaluate rows in chunks of this size (each chunk's graph is freed
        # before the next); exact for batch-separable targets, bounds autograd memory
        self.grad_chunk = grad_chunk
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

    def components(self, x: Tensor, group: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """(N, D) -> (log_q, score), each (N,). score = -inf where log_q = -inf.

        ``group`` (N,) int64 is required iff the path is grouped."""
        if x.dim() != 2:
            raise ShapeError(f"components expects (N, D), got {tuple(x.shape)}")
        if self.grouped:
            if group is None or group.shape != x.shape[:1]:
                raise ShapeError("grouped path needs a (N,) group index per row")
            args = (x, group)
        else:
            args = (x,)
        log_q = _check_density_output("log_reference", self._log_reference(x), x)
        if self._log_likelihood is not None:
            score = _check_density_output("log_likelihood", self._log_likelihood(*args), x)
        else:
            log_p = _check_density_output("log_target", self._log_target(*args), x)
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
        # own immutable copies: the device/dtype cache below is never invalidated
        self.loc, self.scale = loc.detach().clone(), scale.detach().clone()
        self.dim = loc.shape[0]
        self._cache: dict = {}

    def _params(self, device, dtype):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (device, dtype)
        if key not in self._cache:  # avoid a host->device copy on every call
            loc = self.loc.to(device=device, dtype=dtype)
            scale = self.scale.to(device=device, dtype=dtype)
            const = -(self.scale.double().log().sum() + 0.5 * self.dim * math.log(2 * math.pi))
            self._cache[key] = (loc, scale, float(const))
        return self._cache[key]

    def log_prob(self, x: Tensor) -> Tensor:
        loc, scale, const = self._params(x.device, x.dtype)
        z = (x - loc) / scale
        return -0.5 * z.pow(2).sum(-1) + const

    def sample(self, n: int, *, generator, device, dtype) -> Tensor:
        loc, scale, _ = self._params(device, dtype)
        z = torch.randn(n, self.dim, generator=generator, device=device, dtype=dtype)
        return loc + scale * z


class MultivariateNormalReference:
    """Normal reference N(loc, cov) with a full covariance, generator-aware sampling.

    Typical use: a Gaussian fitted to a pilot run or a Laplace approximation, optionally
    widened (``cov * inflation**2``) so every mode of the target has reference mass."""

    def __init__(self, loc, cov):
        loc = torch.as_tensor(loc).detach().clone()
        cov = torch.as_tensor(cov).detach().clone()
        if loc.dim() != 1 or cov.shape != (loc.shape[0], loc.shape[0]):
            raise ShapeError("loc must have shape (D,) and cov shape (D, D)")
        if not (torch.isfinite(loc).all() and torch.isfinite(cov).all()):
            raise ValueError("loc and cov must be finite")
        cov64 = cov.double()
        scale = float(cov64.abs().max())
        if float((cov64 - cov64.T).abs().max()) > 1e-10 * scale:  # relative to the covariance's size
            raise ValueError("cov must be symmetric")
        # exactly symmetric without arithmetic (no overflow, no underflow of subnormal entries)
        self.chol = torch.linalg.cholesky(torch.tril(cov64) + torch.tril(cov64, -1).T)  # raises if not PD
        self.loc, self.cov, self.dim = loc, cov, loc.shape[0]
        self._const = float(-(self.chol.diagonal().log().sum() + 0.5 * self.dim * math.log(2 * math.pi)))
        self._cache: dict = {}

    def _params(self, device, dtype):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (device, dtype)
        if key not in self._cache:
            chol = self.chol.to(dtype=dtype)
            d = chol.diagonal()
            if not (torch.isfinite(chol).all() and (d > 0).all()):
                raise ValueError(f"the covariance's Cholesky factor is not representable in {dtype}")
            loc = self.loc.to(dtype=dtype)
            if not torch.isfinite(loc).all():
                raise ValueError(f"the reference mean is not representable in {dtype}")
            self._cache[key] = (loc.to(device), chol.to(device))
        return self._cache[key]

    def log_prob(self, x: Tensor) -> Tensor:
        loc, chol = self._params(x.device, x.dtype)
        z = torch.linalg.solve_triangular(chol, (x - loc).T, upper=False).T
        return -0.5 * z.pow(2).sum(-1) + self._const

    def sample(self, n: int, *, generator, device, dtype) -> Tensor:
        loc, chol = self._params(device, dtype)
        z = torch.randn(n, self.dim, generator=generator, device=device, dtype=dtype)
        return loc + z @ chol.T
