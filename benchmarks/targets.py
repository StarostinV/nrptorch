"""Benchmark targets with exact samplers (ground truth by 10^6 exact draws).

Every target: normalized log density ``log_prob`` (N, D) -> (N,), a diagonal
normal reference scale, an exact sampler, and optionally a mode indicator
(1 = the "negative" mode) with its exact weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

F64 = torch.float64
LOG2PI = math.log(2 * math.pi)


@dataclass
class Target:
    name: str
    D: int
    log_prob: Callable
    ref_scale: torch.Tensor  # (D,)
    exact_sample: Callable  # (n, generator) -> (n, D) float64 cpu
    indicator: Optional[Callable] = None  # (..., D) -> (...,) bool, the minority/negative mode
    family: str = ""
    truth: dict = field(default_factory=dict)

    def compute_truth(self, n=1_000_000, seed=12345):
        g = torch.Generator().manual_seed(seed)
        x = self.exact_sample(n, g)
        self.truth = dict(mean=x.mean(0), sd=x.std(0), n_exact=n)
        if self.indicator is not None:
            self.truth["w_ind"] = float(self.indicator(x).double().mean())
        return self


def _gauss_logpdf(x, mean, sd):
    return (-0.5 * ((x - mean) / sd) ** 2 - math.log(sd) - 0.5 * LOG2PI).sum(-1)


def gauss_iso(D, mu=2.0, s=0.2, ref=3.0):
    def log_prob(x):
        return _gauss_logpdf(x, mu, s)

    def sample(n, g):
        return mu + s * torch.randn(n, D, generator=g, dtype=F64)
    return Target(f"gauss_iso_{D}", D, log_prob, torch.full((D,), ref, dtype=F64), sample,
                  family="gaussian")


def gauss_corr(D, rho=0.95, s=0.5, ref=3.0):
    idx = torch.arange(D, dtype=F64)
    cov = s ** 2 * rho ** (idx[:, None] - idx[None, :]).abs()
    L = torch.linalg.cholesky(cov)
    prec = torch.cholesky_inverse(L)
    logdet = 2 * L.diagonal().log().sum()
    const = float(-0.5 * logdet - 0.5 * D * LOG2PI)

    def log_prob(x):
        P = prec.to(x)
        return -0.5 * ((x @ P) * x).sum(-1) + const

    def sample(n, g):
        return torch.randn(n, D, generator=g, dtype=F64) @ L.T
    return Target(f"gauss_corr_{D}", D, log_prob, torch.full((D,), ref, dtype=F64), sample,
                  family="gaussian")


def _mixture(name, D, weights, means, sds, ref):
    """Isotropic Gaussian components; means are scalars applied to every coordinate."""
    logw = [math.log(w) for w in weights]

    def log_prob(x):
        comps = [lw + _gauss_logpdf(x, m, s) for lw, m, s in zip(logw, means, sds)]
        return torch.logsumexp(torch.stack(comps), 0)

    def sample(n, g):
        c = torch.multinomial(torch.tensor(weights, dtype=F64), n, replacement=True, generator=g)
        m = torch.tensor(means, dtype=F64)[c][:, None]
        s = torch.tensor(sds, dtype=F64)[c][:, None]
        return m + s * torch.randn(n, D, generator=g, dtype=F64)

    def indicator(x):
        return x.mean(-1) < 0
    return Target(name, D, log_prob, torch.full((D,), ref, dtype=F64), sample, indicator,
                  family="multimodal")


def mixture_sep(D, sep=2.5, sd=0.5, w_neg=0.3, ref=4.0):
    """Two well-separated equal-width modes at -sep*1 and +sep*1, unequal weights."""
    return _mixture(f"mix_sep_{D}", D, [w_neg, 1 - w_neg], [-sep, sep], [sd, sd], ref)


def mixture_entropic(D, sep=3.0, narrow=0.2, wide=1.0, ref=4.0):
    """Equal weights, narrow mode at -sep (entropic bottleneck: hot chains favour the wide mode)."""
    return _mixture(f"mix_entropic_{D}", D, [0.5, 0.5], [-sep, sep], [narrow, wide], ref)


def funnel(D, scale_v=3.0):
    """Neal's funnel: v ~ N(0, 3^2), x_i | v ~ N(0, e^v), i = 1..D-1."""
    def log_prob(x):
        v = x[:, 0]
        xs = x[:, 1:]
        lv = -0.5 * (v / scale_v) ** 2 - math.log(scale_v) - 0.5 * LOG2PI
        lx = (-0.5 * xs ** 2 * torch.exp(-v)[:, None] - 0.5 * v[:, None] - 0.5 * LOG2PI).sum(-1)
        return lv + lx

    def sample(n, g):
        v = scale_v * torch.randn(n, 1, generator=g, dtype=F64)
        return torch.cat([v, torch.exp(v / 2) * torch.randn(n, D - 1, generator=g, dtype=F64)], 1)
    ref = torch.cat([torch.tensor([scale_v]), torch.full((D - 1,), 10.0)]).to(F64)
    return Target(f"funnel_{D}", D, log_prob, ref, sample, family="funnel")


def double_well(D, h=6.0, tilt=0.5, sd_rest=1.0, ref=2.0):
    """x_1 ~ exp(-h (x_1^2 - 1)^2 + tilt x_1) (barrier ~h nats), other coords N(0, sd_rest^2)."""
    grid = torch.linspace(-3.5, 3.5, 400_001, dtype=F64)
    lu = -h * (grid ** 2 - 1) ** 2 + tilt * grid
    dx = float(grid[1] - grid[0])
    logZ = float(torch.logsumexp(lu, 0)) + math.log(dx)
    cdf = torch.cumsum(torch.exp(lu - logZ) * dx, 0)
    cdf = cdf / cdf[-1]

    def log_prob(x):
        x1 = x[:, 0]
        l1 = -h * (x1 ** 2 - 1) ** 2 + tilt * x1 - logZ
        return l1 + _gauss_logpdf(x[:, 1:], 0.0, sd_rest)

    def sample(n, g):
        u = torch.rand(n, generator=g, dtype=F64)
        i = torch.searchsorted(cdf, u).clamp(1, grid.numel() - 1)
        c0, c1 = cdf[i - 1], cdf[i]
        x1 = grid[i - 1] + (u - c0) / (c1 - c0).clamp(min=1e-300) * dx
        rest = sd_rest * torch.randn(n, D - 1, generator=g, dtype=F64)
        return torch.cat([x1[:, None], rest], 1)

    def indicator(x):
        return x[..., 0] < 0
    return Target(f"double_well_{D}", D, log_prob, torch.full((D,), ref, dtype=F64), sample,
                  indicator, family="multimodal")


SUITE = {
    "gauss_iso_4": lambda: gauss_iso(4),
    "gauss_iso_16": lambda: gauss_iso(16),
    "gauss_iso_64": lambda: gauss_iso(64),
    "gauss_corr_16": lambda: gauss_corr(16),
    "mix_sep_2": lambda: mixture_sep(2),
    "mix_sep_10": lambda: mixture_sep(10),
    "mix_entropic_5": lambda: mixture_entropic(5),
    "funnel_10": lambda: funnel(10),
    "double_well_5": lambda: double_well(5),
}


_CACHE: dict = {}


def get(name: str) -> Target:
    if name not in _CACHE:
        _CACHE[name] = SUITE[name]().compute_truth()
    return _CACHE[name]
