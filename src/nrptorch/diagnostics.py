"""Convergence diagnostics across independent ladders (host-side, numpy).

Inputs are draws of one scalar quantity with shape (S, C): S draws per chain,
C independent chains (here: independent ladders' cold slots). Never pass
interacting walkers or different temperatures as chains.

Definitions follow Vehtari, Gelman, Simpson, Carpenter, Buerkner (2021),
"Rank-normalization, folding, and localization: an improved R-hat":
* ess_mean: multi-chain ESS of the raw draws on split chains (Geyer initial
  monotone sequence), the ESS of the posterior mean estimate;
* ess_bulk: ess on rank-normalized split chains;
* ess_tail: min ESS of the 5% and 95% quantile indicators;
* constant input gives NaN (arviz returns the draw count; a mode indicator
  that never switches must not report full ESS); frozen chains that disagree
  give R-hat = inf; NaN/inf draws raise ValueError (arviz returns NaN).
  Aggregate with NaN-propagating min/max so invalid coordinates surface.
Matches arviz-stats 1.x to floating precision on non-constant input.
* rhat: max of rank-normalized split R-hat on the draws and on |x - median|.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().double().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected (S, C) draws, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("draws contain NaN/inf; diagnostics are undefined")
    return x


def split_chains(x) -> np.ndarray:
    x = _np(x)
    half = x.shape[0] // 2
    return np.concatenate([x[:half], x[x.shape[0] - half:]], axis=1)


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    flat = a.ravel()
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    avg = start + (counts + 1) / 2.0
    return avg[inv].reshape(a.shape)


def rank_normalize(x) -> np.ndarray:
    x = _np(x)
    r = _rankdata_avg(x)
    p = (r - 0.375) / (x.size + 0.25)
    return torch.special.ndtri(torch.from_numpy(p)).numpy()


def _autocov(x: np.ndarray) -> np.ndarray:
    S = x.shape[0]
    n = 1 << int(math.ceil(math.log2(2 * S)))
    xc = x - x.mean(0, keepdims=True)
    f = np.fft.rfft(xc, n=n, axis=0)
    return np.fft.irfft(f * np.conj(f), n=n, axis=0)[:S] / S


def ess(x) -> float:
    """Multi-chain ESS without splitting (Geyer initial monotone sequence)."""
    x = _np(x)
    S, C = x.shape
    if S < 4:
        return float("nan")
    acov = _autocov(x)
    chain_mean = x.mean(0)
    mean_var = (acov[0] * S / (S - 1)).mean()
    var_plus = mean_var * (S - 1) / S
    if C > 1:
        var_plus += chain_mean.var(ddof=1)
    if not np.isfinite(var_plus) or var_plus <= 0:
        return float("nan")
    rho = np.zeros(S)
    rho[0] = 1.0
    rho_even = 1.0
    rho_odd = 1.0 - (mean_var - acov[1].mean()) / var_plus
    rho[1] = rho_odd
    t = 1
    while t < S - 3 and (rho_even + rho_odd) > 0:
        rho_even = 1.0 - (mean_var - acov[t + 1].mean()) / var_plus
        rho_odd = 1.0 - (mean_var - acov[t + 2].mean()) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:  # arviz-stats >= 0.x convention (older arviz used rho_odd)
        rho[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    n = S * C
    tau = -1.0 + 2.0 * rho[: max_t + 1].sum() + rho[max_t + 1]
    tau = max(tau, 1.0 / math.log10(n))
    return float(n / tau)


def ess_mean(x) -> float:
    return ess(split_chains(x))


def ess_bulk(x) -> float:
    return ess(rank_normalize(split_chains(x)))


def ess_tail(x, prob=(0.05, 0.95)) -> float:
    x = _np(x)
    out = []
    for p in prob:
        q = np.quantile(x, p)  # over all draws (incl. a middle draw dropped by splitting)
        out.append(ess(split_chains(x <= q)))
    return float(min(out))


def _rhat(x: np.ndarray) -> float:
    S, C = x.shape
    between = S * x.mean(0).var(ddof=1)
    within = x.var(0, ddof=1).mean()
    if within <= 1e-12 * (between + within):  # every chain frozen (up to rounding)
        return float("inf") if between > 0 else float("nan")
    return float(math.sqrt((between / within + S - 1) / S))


def rhat(x) -> float:
    xs = split_chains(x)
    bulk = _rhat(rank_normalize(xs))
    folded = _rhat(rank_normalize(np.abs(xs - np.median(xs))))
    return float(max(bulk, folded))


def summarize(samples, names=None) -> dict:
    """Per-coordinate ess_bulk / ess_tail / ess_mean / rhat for (S, B, D) cold draws."""
    x = samples.detach().double().cpu().numpy() if isinstance(samples, torch.Tensor) else np.asarray(samples)
    if x.ndim != 3:
        raise ValueError("samples must be (S, B, D)")
    D = x.shape[2]
    names = names or [f"x{d}" for d in range(D)]
    out = {}
    for d in range(D):
        xd = x[:, :, d]
        out[names[d]] = dict(ess_bulk=ess_bulk(xd), ess_tail=ess_tail(xd), ess_mean=ess_mean(xd),
                             rhat=rhat(xd))
    return out
