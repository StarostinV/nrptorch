"""Combining local kernels, each with its own tuning (docs/design/ENSEMBLE_DESIGN.md section 3a).

``Mixture([(k1, w1), (k2, w2), ...])`` applies one component per unit and call, chosen at
random with probabilities proportional to the weights and independently of the state.
``Cycle([k1, k2, ...])`` applies every component in order on every call. Each component
leaves every slot's tempered law invariant, so both do too.

Selection unit: a row, or an ensemble when any component is an ensemble explorer (all walkers
of an ensemble then use the same move in that call). ``select="call"`` draws one component for
the whole batch per call. Every component's randomness is drawn at full size on every call, so
the random streams do not depend on the choices; each component then runs once, on the units
that chose it.

Tuning: component m has its own step size per slot (the sampler stores step sizes with a
trailing component axis, (..., M)), its own ``target_accept`` and ``adapt`` flag. The diagonal
preconditioner is shared.

Multi-component kernels take ``step`` of shape (N, M) and return
``(x, log_q, score, accept (N, M) bool, nonfinite (N,) int64 count of NaN/+inf proposals,
attempted (N, M) bool)``.

Cost note: with ``select="unit"`` each component's subset is found with ``nonzero`` (one host
sync per component and local step); ``select="call"`` needs one sync per local step.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from .ensemble import ensemble_rows


def n_components(explorer) -> int:
    return getattr(explorer, "n_components", 1)


def components(explorer) -> list:
    return list(getattr(explorer, "components", [explorer]))


def component_adapt(explorer) -> list[bool]:
    return [bool(getattr(c, "adapt", True)) for c in components(explorer)]


def component_targets(explorer) -> list[float]:
    return [float(getattr(c, "target_accept", 0.234)) for c in components(explorer)]


def component_default_steps(explorer, D: int) -> list[float]:
    import math
    return [c.default_step(D) if hasattr(c, "default_step") else 2.38 / math.sqrt(D)
            for c in components(explorer)]


def tuning_signature(explorer) -> list[dict]:
    """Per-component warmup settings (adapt flag, acceptance target). They do not change the
    transition, but they change what a resumed warmup does, so checkpoints record them."""
    return [dict(adapt=a, target_accept=t)
            for a, t in zip(component_adapt(explorer), component_targets(explorer))]


def historical_tuning(explorer) -> list[dict]:
    """Settings every explorer had before ``adapt``/``target_accept`` existed (checkpoint v5)."""
    return [dict(adapt=True, target_accept=float(getattr(type(c), "target_accept", 0.234)))
            for c in components(explorer)]


def explorer_signature(e) -> dict:
    return e.config() if hasattr(e, "config") else dict(name=getattr(e, "name", type(e).__name__))


def _check_components(kernels):
    if len(kernels) < 2:
        raise ValueError("a mixture or cycle needs at least two components")
    for k in kernels:
        if hasattr(k, "components"):
            raise ValueError("nested Mixture/Cycle is not supported; list the base explorers")


class _Combined:
    def __init__(self, kernels):
        _check_components(kernels)
        self.components = list(kernels)
        self.n_components = len(self.components)
        self.ensemble = any(getattr(c, "ensemble", False) for c in self.components)

    def initial_step_size(self, K: int, device, dtype) -> Tensor:
        return torch.stack([c.initial_step_size(K, device, dtype) for c in self.components], -1)

    def _draw_components(self, N, D, generator, device, dtype, layout):
        out = []
        for c in self.components:
            kw = dict(layout=layout) if getattr(c, "ensemble", False) else {}
            out.append(c.draw(N, D, generator, device, dtype, **kw))
        return tuple(out)

    @staticmethod
    def _call(c, path, x, lq, sc, beta, step, pre, r, group, layout):
        kw = dict(layout=layout) if getattr(c, "ensemble", False) else {}
        return c.kernel(path, x, lq, sc, beta, step, pre, r, group, **kw)


class Mixture(_Combined):
    """Random choice among local kernels, ``[(explorer, weight), ...]``."""

    name = "mixture"

    def __init__(self, kernels: Sequence, select: str = "unit"):
        kernels = list(kernels)
        if not all(isinstance(t, (tuple, list)) and len(t) == 2 for t in kernels):
            raise ValueError("Mixture takes [(explorer, weight), ...]")
        super().__init__([k for k, _ in kernels])
        w = torch.as_tensor([float(w) for _, w in kernels], dtype=torch.float64)
        if not torch.isfinite(w).all() or not (w >= 0).all() or float(w.max()) <= 0:
            raise ValueError("mixture weights must be nonnegative, finite and not all zero")
        w = w / w.max()
        if select not in ("unit", "call"):
            raise ValueError("select must be 'unit' or 'call'")
        self.weights = (w / w.sum()).tolist()
        self.select = select

    def config(self) -> dict:
        return dict(name=self.name, select=self.select, weights=self.weights,
                    components=[explorer_signature(c) for c in self.components])

    def _n_units(self, N, layout):
        if self.select == "call":
            return 1
        if self.ensemble:
            E, W, S = layout
            return E * S
        return N

    def draw(self, N, D, generator, device, dtype, layout=None):
        if self.ensemble and layout is None:
            raise ValueError("a mixture with an ensemble explorer needs a layout (ensemble_size)")
        u = torch.rand(self._n_units(N, layout), generator=generator, device=device, dtype=torch.float64)
        cum = torch.as_tensor(self.weights, dtype=torch.float64, device=device).cumsum(0)
        choice = torch.searchsorted(cum, u, right=True).clamp(max=self.n_components - 1)
        return choice, self._draw_components(N, D, generator, device, dtype, layout)

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None, layout=None):
        choice, comp_rand = rand
        N = x.shape[0]
        M = self.n_components
        if step.shape != (N, M):
            raise ValueError(f"Mixture: step has shape {tuple(step.shape)}, expected {(N, M)}")
        if self.select == "call":  # one component for every row: run it on the full batch
            m = int(choice[0])
            c = self.components[m]
            x, log_q, score, a, b = self._call(c, path, x, log_q, score, beta, step[:, m], precond_diag,
                                               comp_rand[m], group, layout)
            accept = torch.zeros(N, M, dtype=torch.bool, device=x.device)
            attempted = torch.zeros(N, M, dtype=torch.bool, device=x.device)
            accept[:, m] = a
            attempted[:, m] = True
            return x, log_q, score, accept, b.to(torch.int64), attempted
        if self.ensemble:
            unit_rows = ensemble_rows(layout, x.device)  # (U,W)
        else:
            unit_rows = torch.arange(N, device=x.device)[:, None]
        accept = torch.zeros(N, M, dtype=torch.bool, device=x.device)
        attempted = torch.zeros(N, M, dtype=torch.bool, device=x.device)
        nonfinite = torch.zeros(N, dtype=torch.int64, device=x.device)
        for m, c in enumerate(self.components):
            units = (choice == m).nonzero().squeeze(1)
            if units.numel() == 0:
                continue
            rows = unit_rows[units].reshape(-1)
            if getattr(c, "ensemble", False):
                r = c.take(comp_rand[m], units)
                sub_layout = (units.numel(), layout[1], 1)
            else:
                r = c.take(comp_rand[m], rows)
                sub_layout = None
            g = group[rows] if group is not None else None
            xr, lqr, scr, a, b = self._call(c, path, x[rows], log_q[rows], score[rows], beta[rows],
                                            step[rows, m], precond_diag[rows], r, g, sub_layout)
            x = x.index_copy(0, rows, xr)
            log_q = log_q.index_copy(0, rows, lqr)
            score = score.index_copy(0, rows, scr)
            accept[rows, m] = a
            attempted[rows, m] = True
            nonfinite[rows] = b.to(torch.int64)
        return x, log_q, score, accept, nonfinite, attempted


class Cycle(_Combined):
    """Fixed-order composition: every component, in order, on every call."""

    name = "cycle"

    def __init__(self, kernels: Sequence):
        super().__init__(list(kernels))

    def config(self) -> dict:
        return dict(name=self.name, components=[explorer_signature(c) for c in self.components])

    def draw(self, N, D, generator, device, dtype, layout=None):
        if self.ensemble and layout is None:
            raise ValueError("a cycle with an ensemble explorer needs a layout (ensemble_size)")
        return self._draw_components(N, D, generator, device, dtype, layout)

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None, layout=None):
        N = x.shape[0]
        M = self.n_components
        if step.shape != (N, M):
            raise ValueError(f"Cycle: step has shape {tuple(step.shape)}, expected {(N, M)}")
        accept = torch.zeros(N, M, dtype=torch.bool, device=x.device)
        nonfinite = torch.zeros(N, dtype=torch.int64, device=x.device)
        for m, c in enumerate(self.components):
            x, log_q, score, a, b = self._call(c, path, x, log_q, score, beta, step[:, m],
                                               precond_diag, rand[m], group, layout)
            accept[:, m] = a
            nonfinite = nonfinite + b  # every component's failed proposals count
        return x, log_q, score, accept, nonfinite, torch.ones_like(accept)


def run_local(path, explorer, x, log_q, score, beta, step, precond_diag, rands, group=None,
              layout: Optional[tuple] = None):
    """Apply the explorer once per entry of ``rands`` to flat rows.

    Returns (x, log_q, score, attempts (N,M) int64, accepts (N,M) int64, n_nonfinite () int64),
    with M = 1 for single explorers."""
    N = x.shape[0]
    M = n_components(explorer)
    att = torch.zeros(N, M, dtype=torch.int64, device=x.device)
    acc = torch.zeros(N, M, dtype=torch.int64, device=x.device)
    n_bad = torch.zeros((), dtype=torch.int64, device=x.device)
    kw = dict(layout=layout) if getattr(explorer, "ensemble", False) else {}
    for r in rands:
        out = explorer.kernel(path, x, log_q, score, beta, step, precond_diag, r, group, **kw)
        if M == 1:
            x, log_q, score, a, b = out
            att = att + 1
            acc = acc + a[:, None]
        else:
            x, log_q, score, a, b, t = out
            att = att + t
            acc = acc + a
        n_bad = n_bad + b.sum()
    return x, log_q, score, att, acc, n_bad
