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


def _tuning(obj, adapt: bool, target_accept):
    """Per-explorer tuning flags: ``adapt=False`` keeps the step size fixed through warmup;
    ``target_accept`` overrides the class default acceptance target."""
    obj.adapt = bool(adapt)
    if target_accept is not None:
        if not 0 < target_accept < 1:
            raise ValueError("0 < target_accept < 1")
        obj.target_accept = float(target_accept)


def _take_rows(rand: tuple, idx: Tensor) -> tuple:
    """Randomness of the rows ``idx`` (tensors with a leading row axis; other entries shared)."""
    return tuple(r[idx] if isinstance(r, Tensor) and r.dim() >= 1 else r for r in rand)


class RandomWalkMH:
    """Batched Gaussian RWM. ``step_size`` is a scalar or a length-K sequence."""

    name = "rwm"
    target_accept = 0.234

    @staticmethod
    def default_step(D: int) -> float:
        return 2.38 / D ** 0.5

    def __init__(self, step_size: Union[float, Sequence[float], Tensor] = 0.1, adapt: bool = True,
                 target_accept=None):
        self.step_size = step_size
        _tuning(self, adapt, target_accept)

    take = staticmethod(_take_rows)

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


# ------------------------------------------------------------------ gradient explorers
def _ell_and_grad(path: GeometricPath, x: Tensor, beta: Tensor, group=None):
    """Tempered log density and its gradient at x (N,D), batch-separable targets only.

    Gradients are recomputed (not cached, design decision 3 Dec 2026): one autograd call
    on a detached copy inside enable_grad, so the sampler's no-grad orchestration keeps no
    graph. Returns detached (log_q, score, ell, grad, grad_ok); grad is zeroed where it or
    ell is not finite (grad_ok False there). With path.grad_chunk set, rows are processed in
    chunks (exact for batch-separable targets; bounds autograd memory)."""
    chunk = getattr(path, "grad_chunk", None)
    if chunk is not None and x.shape[0] > chunk:
        parts = [_ell_and_grad_one(path, xc, bc, None if group is None else gc)
                 for xc, bc, gc in zip(x.split(chunk), beta.split(chunk),
                                       (group.split(chunk) if group is not None else [None] * len(x.split(chunk))))]
        return tuple(torch.cat(t) for t in zip(*parts))
    return _ell_and_grad_one(path, x, beta, group)


def _ell_and_grad_one(path: GeometricPath, x: Tensor, beta: Tensor, group=None):
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        lq, sc = path.components(xg, group)
        ell = path.tempered(lq, sc, beta)
        fin = torch.isfinite(ell)
        g, = torch.autograd.grad(torch.where(fin, ell, torch.zeros_like(ell)).sum(), xg)
    g = g.detach()
    ok = fin & torch.isfinite(g).all(-1)
    g = torch.where(ok[:, None], g, torch.zeros_like(g))
    return lq.detach(), sc.detach(), ell.detach(), g, ok


def mala_kernel(path, x, log_q, score, beta, step, precond_diag, z, log_u, group=None):
    """Preconditioned MALA (spec 5.3) with the full asymmetric Hastings ratio:
        y = x + (eps^2/2) M grad ell(x) + eps M^{1/2} z
        log a = ell(y) - ell(x) + log N(x; m(y), eps^2 M) - log N(y; m(x), eps^2 M),
    m(v) = v + (eps^2/2) M grad ell(v). Same signature/returns as rwm_kernel."""
    eps2 = (step ** 2)[:, None]
    lq_x, sc_x, ell_x, g_x, ok_x = _ell_and_grad(path, x, beta, group)
    m_x = x + 0.5 * eps2 * precond_diag * g_x
    y = m_x + step[:, None] * precond_diag.sqrt() * z
    lq_y, sc_y, ell_y, g_y, ok_y = _ell_and_grad(path, y, beta, group)
    m_y = y + 0.5 * eps2 * precond_diag * g_y
    log_fwd = -0.5 * ((y - m_x) ** 2 / (eps2 * precond_diag)).sum(-1)
    log_rev = -0.5 * ((x - m_y) ** 2 / (eps2 * precond_diag)).sum(-1)
    # invalid current state gradient (finite ell, nonfinite grad) is reported too: it freezes
    # the chain silently otherwise (codex review)
    nonfinite = (torch.isnan(ell_y) | (ell_y == float("inf")) | (torch.isfinite(ell_y) & ~ok_y)
                 | (torch.isfinite(ell_x) & ~ok_x))
    log_r = ell_y - ell_x + log_rev - log_fwd
    log_r = torch.where(nonfinite | ~ok_x | ~torch.isfinite(log_r), torch.full_like(log_r, float("-inf")), log_r)
    accept = log_u < log_r.clamp(max=0.0)
    x = torch.where(accept[:, None], y, x)
    log_q = torch.where(accept, lq_y, log_q)
    score = torch.where(accept, sc_y, score)
    return x, log_q, score, accept, nonfinite


def leapfrog(path, x, p, g, step, precond_diag, n_leapfrog, beta, group=None):
    """n_leapfrog leapfrog steps with kinetic energy p^T M p / 2 (M = precond_diag), starting
    from position x, momentum p and gradient g = grad ell(x). Returns the end position, momentum,
    (log_q, score, ell) there and whether every gradient on the way was finite."""
    eps = step[:, None]
    ok = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    y = x
    p = p + 0.5 * eps * g
    for i in range(n_leapfrog):
        y = y + eps * precond_diag * p
        lq_y, sc_y, ell_y, g, ok_i = _ell_and_grad(path, y, beta, group)
        ok = ok & ok_i
        if i < n_leapfrog - 1:
            p = p + eps * g
    p = p + 0.5 * eps * g
    return y, p, lq_y, sc_y, ell_y, ok


def hmc_kernel(path, x, log_q, score, beta, step, precond_diag, p0, log_u, n_leapfrog, group=None,
               max_energy_error=1000.0):
    """Fixed-length HMC (spec 5.4) with diagonal mass H = M^{-1} (M = the adapted proposal
    variance, so the momentum covariance is the inverse of the position scale):
        p ~ N(0, H), kinetic = p^T M p / 2, leapfrog x += eps M p.
    n_leapfrog is the same for every row (lockstep). Divergence: |dH| > max_energy_error or a
    nonfinite energy -> rejected and flagged. Same returns as rwm_kernel."""
    p = p0 / precond_diag.sqrt()  # p0 ~ N(0, I) -> p ~ N(0, M^{-1})
    lq_x, sc_x, ell_x, g, ok_x = _ell_and_grad(path, x, beta, group)
    h0 = -ell_x + 0.5 * (precond_diag * p * p).sum(-1)
    y, p, lq_y, sc_y, ell_y, ok = leapfrog(path, x, p, g, step, precond_diag, n_leapfrog, beta, group)
    ok = ok & ok_x
    h1 = -ell_y + 0.5 * (precond_diag * p * p).sum(-1)
    dh = h1 - h0
    diverged = (~torch.isfinite(dh) & ~(ell_y == float("-inf"))) | (dh.abs() > max_energy_error) \
        | (torch.isfinite(ell_y) & ~ok)
    log_r = torch.where(diverged | ~torch.isfinite(dh), torch.full_like(dh, float("-inf")), -dh)
    accept = log_u < log_r.clamp(max=0.0)
    x = torch.where(accept[:, None], y, x)
    log_q = torch.where(accept, lq_y, log_q)
    score = torch.where(accept, sc_y, score)
    return x, log_q, score, accept, diverged


class _StepSizeMixin:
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


class MALA(_StepSizeMixin):
    """Preconditioned Metropolis-adjusted Langevin explorer (one density+gradient evaluation
    at x and one at the proposal per step)."""

    name = "mala"
    target_accept = 0.574

    def __init__(self, step_size=0.1, adapt: bool = True, target_accept=None):
        self.step_size = step_size
        _tuning(self, adapt, target_accept)

    take = staticmethod(_take_rows)

    @staticmethod
    def default_step(D: int) -> float:
        return 1.65 / D ** (1 / 6)  # optimal MALA scaling eps^2 ~ D^{-1/3} (Roberts & Rosenthal)

    def config(self) -> dict:
        return dict(name=self.name)

    def draw(self, N, D, generator, device, dtype):
        z = torch.randn(N, D, generator=generator, device=device, dtype=dtype)
        log_u = torch.log(torch.rand(N, generator=generator, device=device, dtype=dtype))
        return z, log_u

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None):
        z, log_u = rand
        return mala_kernel(path, x, log_q, score, beta, step, precond_diag, z, log_u, group)


class HMC(_StepSizeMixin):
    """Fixed-length HMC explorer. n_leapfrog leapfrog steps per trajectory (L + 1 gradient
    evaluations); with jitter=True the length is drawn uniformly from {ceil(L/2), ..., L}
    each sweep, the same for every row and independent of the state."""

    name = "hmc"
    target_accept = 0.8

    def __init__(self, step_size=0.1, n_leapfrog=8, jitter=True, adapt: bool = True, target_accept=None):
        if n_leapfrog < 1:
            raise ValueError("n_leapfrog >= 1")
        self.step_size, self.n_leapfrog, self.jitter = step_size, n_leapfrog, jitter
        _tuning(self, adapt, target_accept)

    take = staticmethod(_take_rows)

    def default_step(self, D: int) -> float:
        return 1.0 / (self.n_leapfrog * D ** 0.25)

    def config(self) -> dict:
        """Trajectory settings change the transition: checkpoints validate them."""
        return dict(name=self.name, n_leapfrog=self.n_leapfrog, jitter=self.jitter)

    def draw(self, N, D, generator, device, dtype):
        p0 = torch.randn(N, D, generator=generator, device=device, dtype=dtype)
        log_u = torch.log(torch.rand(N, generator=generator, device=device, dtype=dtype))
        lo = (self.n_leapfrog + 1) // 2 if self.jitter else self.n_leapfrog
        n = int(torch.randint(lo, self.n_leapfrog + 1, (1,), generator=generator, device=device))
        return p0, log_u, n

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None):
        p0, log_u, n = rand
        return hmc_kernel(path, x, log_q, score, beta, step, precond_diag, p0, log_u, n, group)
