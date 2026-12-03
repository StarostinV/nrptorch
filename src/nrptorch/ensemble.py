"""Ensemble (population) explorers: emcee's stretch move and differential-evolution MC.

An ensemble is a block of W rows that target the same distribution: W ladders at one slot
(NRPT, docs/design/ENSEMBLE_DESIGN.md section 2) or W chains (``Untempered``). The sampler passes
``layout = (E, W, S)`` and flat rows ordered ladder-major, row = (e * W + w) * S + s for
block e, walker w and explored slot s. Ensemble u = e * S + s holds the W rows of block e at
slot s; all of them share that slot's beta, step size and group.

Each call is emcee's red-blue update: the walkers of every ensemble are split at random into
two halves of W/2; each half is updated in turn with the other (current) half held fixed, so
each half-update leaves the product of the walkers' tempered laws invariant. One call costs
one density evaluation per walker, the same as one RWM step.

Algorithms and random-number layout follow ``benchmarks/ensemble.py`` (itself checked bitwise
against panpe's torchemcee), generalized from log p to the tempered density
ell_k = log q + beta_k s of each ensemble's slot.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from .paths import GeometricPath


def _split_order(labels: Tensor, k: int) -> Tensor:
    """(U,W) -> (U,W) indices: the walkers with label k in ascending index order, then the
    others in ascending order (torchemcee's boolean-mask order)."""
    U, W = labels.shape
    key = (labels != k).long() * W + torch.arange(W, device=labels.device)
    return torch.argsort(key, dim=1)


def _de_pairs(n: int, device) -> Tensor:
    """Ordered pairs (a, b), a != b, of n source walkers in torchemcee's order: (n(n-1), 2)."""
    rows, cols = torch.tril_indices(n, n, -1, device=device)
    return torch.stack([torch.cat([rows, cols]), torch.cat([cols, rows])], dim=1)


def to_ensembles(t: Tensor, layout) -> Tensor:
    """Flat rows (N, ...) in ladder-major order -> (E*S, W, ...) ensembles."""
    E, W, S = layout
    rest = t.shape[1:]
    return t.reshape(E, W, S, *rest).transpose(1, 2).reshape(E * S, W, *rest)


def from_ensembles(t: Tensor, layout) -> Tensor:
    """Inverse of ``to_ensembles``."""
    E, W, S = layout
    rest = t.shape[2:]
    return t.reshape(E, S, W, *rest).transpose(1, 2).reshape(E * W * S, *rest)


def ensemble_rows(layout, device) -> Tensor:
    """(E*S, W) flat row index of walker w of ensemble u."""
    E, W, S = layout
    u = torch.arange(E * S, device=device)
    e, s = u // S, u % S
    return (e[:, None] * W + torch.arange(W, device=device)[None]) * S + s[:, None]


def _check_layout(layout, N: int, D: int):
    if layout is None:
        raise ValueError("ensemble explorers need a layout (pass ensemble_size to the sampler)")
    E, W, S = layout
    if E * W * S != N:
        raise ValueError(f"layout {layout} does not match {N} rows")
    if W % 2:
        raise ValueError(f"ensemble_size must be even, got {W}")
    if W < 2 * D:
        raise ValueError(f"ensemble_size {W} < 2 * D = {2 * D}: each half must span the space")


def _draw_split(U: int, W: int, generator, device) -> Tensor:
    perm = torch.argsort(torch.rand(U, W, generator=generator, device=device), dim=1)
    return (torch.arange(W, device=device) % 2)[perm]


def _ensemble_update(path: GeometricPath, x, log_q, score, beta, step, rand: dict, layout, group,
                     propose):
    """Two red-blue half-updates of every ensemble. ``propose(s, c, k, ste)`` returns proposals
    y (U,h,D) for the updated half s given the complementary half c, and the log Hastings
    factor (U,h) or None. Returns flat (x, log_q, score, accept (N,), nonfinite (N,))."""
    N, D = x.shape
    _check_layout(layout, N, D)
    E, W, S = layout
    U, h = E * S, W // 2
    xe = to_ensembles(x, layout).clone()
    lqe = to_ensembles(log_q, layout).clone()
    sce = to_ensembles(score, layout).clone()
    be = to_ensembles(beta, layout)[:, :1]  # (U,1)
    ste = to_ensembles(step, layout)[:, 0]  # (U,)
    ge = to_ensembles(group, layout)[:, 0] if group is not None else None
    acc = torch.zeros(U, W, dtype=torch.bool, device=x.device)
    bad = torch.zeros(U, W, dtype=torch.bool, device=x.device)
    g_rows = ge.repeat_interleave(h) if ge is not None else None
    for k in (0, 1):
        order = _split_order(rand["labels"], k)
        upd, src = order[:, :h], order[:, h:]
        s = torch.gather(xe, 1, upd[..., None].expand(U, h, D))
        c = torch.gather(xe, 1, src[..., None].expand(U, W - h, D))
        y, log_f = propose(s, c, k, ste)
        lq_y, sc_y = path.components(y.reshape(U * h, D), g_rows)
        lq_y, sc_y = lq_y.view(U, h), sc_y.view(U, h)
        ell_y = path.tempered(lq_y, sc_y, be)
        b = torch.isnan(ell_y) | (ell_y == float("inf"))
        ell_y = torch.where(b, torch.full_like(ell_y, float("-inf")), ell_y)
        lq_s, sc_s = torch.gather(lqe, 1, upd), torch.gather(sce, 1, upd)
        ell_x = path.tempered(lq_s, sc_s, be)
        a = ((log_f + ell_y - ell_x) if log_f is not None else (ell_y - ell_x)) > rand["log_u"][k]
        xe.scatter_(1, upd[..., None].expand(U, h, D), torch.where(a[..., None], y, s))
        lqe.scatter_(1, upd, torch.where(a, lq_y, lq_s))
        sce.scatter_(1, upd, torch.where(a, sc_y, sc_s))
        acc.scatter_(1, upd, a)
        bad.scatter_(1, upd, b)
    return (from_ensembles(xe, layout), from_ensembles(lqe, layout), from_ensembles(sce, layout),
            from_ensembles(acc, layout), from_ensembles(bad, layout))


class _EnsembleExplorer:
    ensemble = True
    target_accept = 0.234

    def initial_step_size(self, K: int, device, dtype) -> Tensor:
        return torch.ones(K, device=device, dtype=dtype)

    def default_step(self, D: int) -> float:
        return 1.0

    @staticmethod
    def take(rand: dict, idx: Tensor) -> dict:
        """Randomness of the ensembles ``idx`` (in that order)."""
        return {k: (v[idx] if k == "labels" else v[:, idx]) for k, v in rand.items()}


class StretchMove(_EnsembleExplorer):
    """Goodman & Weare (2010) stretch move, as in emcee: y = c - (c - x) Z with c a uniformly
    chosen walker of the other half and Z = ((a - 1) U + 1)^2 / a; accept with probability
    min(1, Z^(D-1) pi_k(y) / pi_k(x)). Affine-invariant: no step size and no preconditioner
    (the sampler's per-slot step size and preconditioner are ignored). ``a`` is fixed."""

    name = "stretch"

    def __init__(self, a: float = 2.0, adapt: bool = False):
        if a <= 1:
            raise ValueError("stretch parameter a must be > 1")
        if adapt:
            raise ValueError("the stretch move has no step size to adapt")
        self.a, self.adapt = float(a), False

    def config(self) -> dict:
        return dict(name=self.name, a=self.a)

    def draw(self, N, D, generator, device, dtype, layout=None):
        _check_layout(layout, N, D)
        E, W, S = layout
        U, h = E * S, W // 2
        return dict(labels=_draw_split(U, W, generator, device),
                    zz_u=torch.rand(2, U, h, generator=generator, device=device, dtype=dtype),
                    rint=torch.randint(W - h, (2, U, h), generator=generator, device=device),
                    log_u=torch.log(torch.rand(2, U, h, generator=generator, device=device, dtype=dtype)))

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None, layout=None):
        a = self.a
        D = x.shape[1]

        def propose(s, c, k, ste):
            U, h, _ = s.shape
            zz = ((a - 1.0) * rand["zz_u"][k] + 1) ** 2.0 / a  # (U,h)
            factors = (D - 1.0) * torch.log(zz)
            cr = torch.gather(c, 1, rand["rint"][k][..., None].expand(U, h, D))
            return cr - (cr - s) * zz[..., None], factors

        return _ensemble_update(path, x, log_q, score, beta, step, rand, layout, group, propose)


class DEMove(_EnsembleExplorer):
    """Differential-evolution move (ter Braak 2006; torchemcee DEMove): y = x + gamma (c_b - c_a)
    with (a, b) a uniformly chosen ordered pair of distinct walkers of the other half and
    gamma = step * gamma0 * (1 + sigma n), n ~ N(0, 1). Symmetric proposal.

    ``gamma0`` defaults to 2.38 / sqrt(2 D). The slot's step size multiplies it and is tuned
    in warmup toward ``target_accept`` unless ``adapt=False``. The mode-jumping move is
    ``DEMove(gamma0=1.0, adapt=False)``, usually as a ``Mixture`` component."""

    name = "de"

    def __init__(self, gamma0: Optional[float] = None, sigma: float = 1e-5, adapt: bool = True,
                 target_accept: Optional[float] = None):
        if gamma0 is not None and gamma0 <= 0:
            raise ValueError("gamma0 must be positive")
        self.gamma0, self.sigma, self.adapt = gamma0, float(sigma), adapt
        if target_accept is not None:
            if not 0 < target_accept < 1:
                raise ValueError("0 < target_accept < 1")
            self.target_accept = float(target_accept)

    def base_gamma(self, D: int) -> float:
        return self.gamma0 if self.gamma0 is not None else 2.38 / math.sqrt(2 * D)

    def config(self) -> dict:
        return dict(name=self.name, gamma0=self.gamma0, sigma=self.sigma)

    def draw(self, N, D, generator, device, dtype, layout=None):
        _check_layout(layout, N, D)
        E, W, S = layout
        U, h = E * S, W // 2
        if h < 2:
            raise ValueError("DE needs ensemble_size >= 4 (two distinct walkers in the other half)")
        return dict(labels=_draw_split(U, W, generator, device),
                    pair_idx=torch.randint(h * (h - 1), (2, U, h), generator=generator, device=device),
                    gamma_n=torch.randn(2, U, h, generator=generator, device=device, dtype=dtype),
                    log_u=torch.log(torch.rand(2, U, h, generator=generator, device=device, dtype=dtype)))

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None, layout=None):
        D = x.shape[1]
        g0 = float(self.base_gamma(D))
        sigma = self.sigma
        pairs = _de_pairs(layout[1] // 2, x.device) if layout is not None else None

        def propose(s, c, k, ste):
            U, h, _ = s.shape
            pr = pairs[rand["pair_idx"][k]]  # (U,h,2)
            ca = torch.gather(c, 1, pr[..., 0:1].expand(U, h, D))
            cb = torch.gather(c, 1, pr[..., 1:2].expand(U, h, D))
            base = (g0 * ste)[:, None]  # (U,1)
            gamma = base * (1 + sigma * rand["gamma_n"][k])  # (U,h)
            return s + gamma[..., None] * (cb - ca), None

        return _ensemble_update(path, x, log_q, score, beta, step, rand, layout, group, propose)
