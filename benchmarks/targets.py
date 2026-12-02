"""Benchmark targets with exact samplers and analytic ground truth.

Every target: normalized log density ``log_prob`` (N, D) -> (N,), a diagonal
normal reference scale, an exact sampler (used for missed-mode
initialization and truth cross-checks), analytic per-coordinate mean and sd,
and optionally a mode indicator (True = the minority/"negative" region) with
its analytic probability. The double well's truth is by quadrature on a
4e5-point grid (accurate to ~1e-8).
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
    # Gaussian mixtures: component responsibilities r_m(x) (exact weights via E_p[r_m] = w_m)
    responsibilities: Optional[Callable] = None  # (N, D) float64 -> (N, M)
    start_sample: Optional[Callable] = None  # missed-mode init: (n, generator) -> exact draws of one mode

    def check_truth(self, n=1_000_000, seed=12345):
        """Exact-sample moments minus analytic truth, in units of their MC standard error."""
        g = torch.Generator().manual_seed(seed)
        x = self.exact_sample(n, g)
        z = {"mean": ((x.mean(0) - self.truth["mean"]) / (self.truth["sd"] / math.sqrt(n))).abs().max()}
        if self.indicator is not None:
            w = self.truth["w_ind"]
            z["w_ind"] = abs(float(self.indicator(x).double().mean()) - w) / math.sqrt(w * (1 - w) / n)
        return {k: float(v) for k, v in z.items()}


def _gauss_logpdf(x, mean, sd):
    return (-0.5 * ((x - mean) / sd) ** 2 - math.log(sd) - 0.5 * LOG2PI).sum(-1)


def gauss_iso(D, mu=2.0, s=0.2, ref=3.0):
    def log_prob(x):
        return _gauss_logpdf(x, mu, s)

    def sample(n, g):
        return mu + s * torch.randn(n, D, generator=g, dtype=F64)
    return Target(f"gauss_iso_{D}", D, log_prob, torch.full((D,), ref, dtype=F64), sample,
                  family="gaussian", truth=dict(mean=torch.full((D,), mu, dtype=F64),
                                                sd=torch.full((D,), s, dtype=F64)))


def gauss_corr(D, rho=0.95, s=0.5, ref=3.0):
    idx = torch.arange(D, dtype=F64)
    cov = s ** 2 * rho ** (idx[:, None] - idx[None, :]).abs()
    L = torch.linalg.cholesky(cov)
    prec = torch.cholesky_inverse(L)
    logdet = 2 * L.diagonal().log().sum()
    const = float(-0.5 * logdet - 0.5 * D * LOG2PI)

    cache = {}

    def log_prob(x):
        key = (x.device, x.dtype)
        if key not in cache:
            cache[key] = prec.to(x)
        return -0.5 * ((x @ cache[key]) * x).sum(-1) + const

    def sample(n, g):
        return torch.randn(n, D, generator=g, dtype=F64) @ L.T
    return Target(f"gauss_corr_{D}", D, log_prob, torch.full((D,), ref, dtype=F64), sample,
                  family="gaussian", truth=dict(mean=torch.zeros(D, dtype=F64),
                                                sd=torch.full((D,), s, dtype=F64)))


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
    mean = sum(w * m for w, m in zip(weights, means))
    var = sum(w * (s ** 2 + m ** 2) for w, m, s in zip(weights, means, sds)) - mean ** 2
    # per component, mean(x) ~ N(m, s^2 / D)
    w_ind = sum(w * 0.5 * math.erfc(m * math.sqrt(D) / s / math.sqrt(2))
                for w, m, s in zip(weights, means, sds))
    truth = dict(mean=torch.full((D,), mean, dtype=F64), sd=torch.full((D,), math.sqrt(var), dtype=F64),
                 w_ind=w_ind)
    return Target(name, D, log_prob, torch.full((D,), ref, dtype=F64), sample, indicator,
                  family="multimodal", truth=truth)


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
    # Var x_i = E[e^v] = exp(scale_v^2 / 2)
    sd = torch.cat([torch.tensor([scale_v]), torch.full((D - 1,), math.exp(scale_v ** 2 / 4))]).to(F64)
    return Target(f"funnel_{D}", D, log_prob, ref, sample, family="funnel",
                  truth=dict(mean=torch.zeros(D, dtype=F64), sd=sd))


def double_well(D, h=6.0, tilt=0.5, sd_rest=1.0, ref=2.0):
    """x_1 ~ exp(-h (x_1^2 - 1)^2 + tilt x_1) (barrier ~h nats), other coords N(0, sd_rest^2)."""
    grid = torch.linspace(-3.5, 3.5, 400_001, dtype=F64)
    lu = -h * (grid ** 2 - 1) ** 2 + tilt * grid
    dx = float(grid[1] - grid[0])
    # trapezoid quadrature throughout: density, CDF (piecewise linear) and moments agree
    m = float(lu.max())
    pu = torch.exp(lu - m)
    Zt = float(torch.trapezoid(pu, dx=dx))
    logZ = m + math.log(Zt)
    dens = pu / Zt
    cdf = torch.cat([torch.zeros(1, dtype=F64), torch.cumsum((dens[1:] + dens[:-1]) * dx / 2, 0)])
    cdf = cdf / cdf[-1]
    m1 = float(torch.trapezoid(dens * grid, dx=dx))
    sd1 = math.sqrt(float(torch.trapezoid(dens * grid ** 2, dx=dx)) - m1 ** 2)
    w_neg = float(cdf[grid.numel() // 2])  # grid is symmetric: midpoint is x = 0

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
    truth = dict(mean=torch.cat([torch.tensor([m1]), torch.zeros(D - 1)]).to(F64),
                 sd=torch.cat([torch.tensor([sd1]), torch.full((D - 1,), sd_rest)]).to(F64),
                 w_ind=w_neg)
    return Target(f"double_well_{D}", D, log_prob, torch.full((D,), ref, dtype=F64), sample,
                  indicator, family="multimodal", truth=truth)


def gmm(D, M, sep, seed, scale_range=(0.5, 2.0), eig_range=(0.25, 4.0), w_floor=0.05):
    """Gaussian mixture with random SPD covariances and unequal weights (exact truth).

    Covariance of component m: s_m * Q_m diag(lam_m) Q_m^T with Q_m Haar-random,
    lam ~ logU(eig_range), s_m ~ logU(scale_range) (width disparity between modes).
    Weights ~ Dirichlet(1), floored at w_floor and renormalized.
    Means: drawn by rejection in a box until every pair is separated by at least
    `sep` in the Mahalanobis metric of the pooled (average) component covariance
    in both directions: min(dist_{Sigma_a}, dist_{Sigma_b}) >= sep.
    """
    g = torch.Generator().manual_seed(seed)
    covs, chols = [], []
    for _ in range(M):
        A = torch.randn(D, D, generator=g, dtype=F64)
        Q, R = torch.linalg.qr(A)
        Q = Q * torch.sign(torch.diagonal(R))
        lo, hi = (math.log(v) for v in eig_range)
        lam = torch.exp(lo + (hi - lo) * torch.rand(D, generator=g, dtype=F64))
        slo, shi = (math.log(v) for v in scale_range)
        s = math.exp(slo + (shi - slo) * float(torch.rand(1, generator=g, dtype=F64)))
        C = s * (Q * lam) @ Q.T
        C = 0.5 * (C + C.T)
        covs.append(C)
        chols.append(torch.linalg.cholesky(C))
    covs = torch.stack(covs)
    chols = torch.stack(chols)
    precs = torch.cholesky_inverse(chols)
    e = -torch.log(torch.rand(M, generator=g, dtype=F64))  # Dirichlet(1) via exponentials
    w = e / e.sum()
    w = torch.clamp(w, min=w_floor)
    w = w / w.sum()
    box = sep * math.sqrt(scale_range[1] * eig_range[1]) * max(1.0, M ** (1.0 / D))
    for _ in range(100000):
        mu = (torch.rand(M, D, generator=g, dtype=F64) * 2 - 1) * box
        ok = True
        for a in range(M):
            for b in range(a + 1, M):
                d = mu[a] - mu[b]
                da = float(d @ precs[a] @ d) ** 0.5
                db = float(d @ precs[b] @ d) ** 0.5
                if min(da, db) < sep:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            break
    else:
        raise RuntimeError("could not place separated means")
    logdets = 2 * torch.log(torch.diagonal(chols, dim1=-2, dim2=-1)).sum(-1)
    consts = torch.log(w) - 0.5 * logdets - 0.5 * D * LOG2PI
    cache = {}

    def comp_logp(x):
        key = (x.device, x.dtype)
        if key not in cache:
            cache[key] = (mu.to(x), precs.to(x), consts.to(x))
        m_, P_, c_ = cache[key]
        diff = x[:, None, :] - m_[None]  # (N, M, D)
        maha = torch.einsum("nmd,mde,nme->nm", diff, P_, diff)
        return c_[None] - 0.5 * maha  # (N, M) = log w_m + log N_m(x)

    def log_prob(x):
        return torch.logsumexp(comp_logp(x), -1)

    def responsibilities(x):
        lp = comp_logp(x)
        return torch.softmax(lp, -1)

    def sample(n, g2):
        c = torch.multinomial(w, n, replacement=True, generator=g2)
        z = torch.randn(n, D, generator=g2, dtype=F64)
        return mu[c] + torch.einsum("nde,ne->nd", chols[c], z)

    big = int(torch.argmax(w))

    def start_sample(n, g2):  # exact draws from the largest component only
        z = torch.randn(n, D, generator=g2, dtype=F64)
        return mu[big] + z @ chols[big].T

    mean = (w[:, None] * mu).sum(0)
    second = (w[:, None, None] * (covs + mu[:, :, None] * mu[:, None, :])).sum(0)
    cov = second - torch.outer(mean, mean)
    sd = cov.diagonal().sqrt()
    ref = float((mu.abs().max() + 3 * sd.max()).item()) / 2.0
    truth = dict(mean=mean, sd=sd, cov=cov, weights=w, mu=mu, n_comp=M, sep=sep)
    return Target(f"gmm_d{D}_m{M}_s{sep:g}", D, log_prob, torch.full((D,), ref, dtype=F64), sample,
                  family="gmm", truth=truth, responsibilities=responsibilities,
                  start_sample=start_sample)


GMM_SUITE = {f"gmm_d{D}_m{M}_s{s}": (lambda D=D, M=M, s=s: gmm(D, M, s, seed=1000 + 10 * D + M + s))
             for D, M in ((2, 4), (8, 4), (16, 8), (32, 4)) for s in (6, 10)}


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
    **GMM_SUITE,
}


_CACHE: dict = {}


def get(name: str) -> Target:
    if name not in _CACHE:
        _CACHE[name] = SUITE[name]()
    return _CACHE[name]
