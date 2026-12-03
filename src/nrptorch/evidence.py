"""Log-evidence from the scores NRPT caches: stepping stone (forward and reverse) and
thermodynamic integration (plain and variance-corrected).

On the geometric path pi_beta ∝ q exp(beta s) with a normalized reference q and score s,

    log Z = log ∫ q exp(s) = sum_i log E_{pi_{beta_i}}[exp(h_i s)],     h_i = beta_{i+1} - beta_i
            (stepping stone, SS; exact for any ladder)
          = -sum_i log E_{pi_{beta_{i+1}}}[exp(-h_i s)]
            (reverse SS; requires supp pi_{beta_i} ⊆ supp pi_{beta_{i+1}}, which fails at the first
             edge when the target density is zero where the reference is not)
          = ∫_0^1 E_{pi_beta}[s] dbeta
            (thermodynamic integration, TI; trapezoid rule over the ladder, with the corrected
             version subtracting h_i^2 (Var_{i+1} - Var_i) / 12, since dE_beta[s]/dbeta = Var_beta(s)
             [Friel, Hurn & Wyse 2014]; TI is -inf when the reference has mass where s = -inf).

With the prior as reference, Z is the marginal likelihood. All four estimates come from the
same sweeps at no extra density evaluations: after each production sweep the accumulator adds,
per ladder and temperature, the score's Welford moments and the log-sum-exp of the SS terms.

Numerics: float64 accumulators; SS terms only ever enter through ``torch.logaddexp`` /
``torch.logsumexp`` (no exponential is formed, so large scores cannot overflow); scores of -inf
(zero target density) are counted separately and excluded from the moments; NaN scores propagate
to NaN estimates and are counted.

Uncertainty: the independent units are the ladders (or the ensembles of ladders with an ensemble
explorer). MCSE = leave-one-unit-out jackknife of the pooled estimate, per group. It captures
Monte Carlo variability between units, not a bias common to all of them (a mode that no ladder
found).

Accumulators are per call of ``NRPT.sample`` and mergeable (``merge``): the statistics of two
consecutive calls merged equal those of one call over the same sweeps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

F64 = torch.float64
NINF = float("-inf")


class EvidenceAccumulator:
    """Per-(ladder, temperature) streaming statistics of the scores. Shapes: B ladders, K slots."""

    def __init__(self, betas: Tensor, n_groups: int = 1, unit_size: Optional[int] = None):
        """``betas``: (B, K) inverse temperatures of every ladder (frozen during sampling).
        ``n_groups`` / ``unit_size``: layout of the run (G contiguous groups of ladders; independent
        units of ``unit_size`` consecutive ladders, i.e. ensembles), used by ``result()``."""
        self.betas = betas.detach().to(F64).clone()
        self.n_groups = int(n_groups)
        self.unit_size = int(unit_size) if unit_size else 1
        B0 = self.betas.shape[0]
        if B0 % self.n_groups or (B0 // self.n_groups) % self.unit_size:
            raise ValueError("ladders must split into n_groups groups of whole units")
        B, K = self.betas.shape
        dev = self.betas.device
        z = lambda *s: torch.zeros(*s, dtype=F64, device=dev)  # noqa: E731
        self.n = 0  # sweeps
        self.n_fin = z(B, K)  # finite scores per slot
        self.n_ninf = z(B, K)  # -inf scores
        self.n_nan = z(B, K)  # NaN / +inf scores
        self.mean = z(B, K)  # Welford mean of finite scores
        self.m2 = z(B, K)  # Welford sum of squared deviations
        self.lse_f = torch.full((B, K - 1), NINF, dtype=F64, device=dev)  # log sum exp(h s_i)
        self.lse_r = torch.full((B, K - 1), NINF, dtype=F64, device=dev)  # log sum exp(-h s_{i+1})

    @classmethod
    def from_state(cls, state, unit_size: Optional[int] = None) -> "EvidenceAccumulator":
        from .state import ladder_params
        return cls(ladder_params(state)[0], state.n_groups, unit_size)

    def update(self, scores: Tensor) -> None:
        """Add one sweep: ``scores`` (B, K), the cached score of every ladder and slot."""
        s = scores.detach().to(F64)
        h = self.betas[:, 1:] - self.betas[:, :-1]
        fin = torch.isfinite(s)
        ninf = s == NINF
        bad = ~(fin | ninf)  # NaN or +inf
        self.n += 1
        self.n_ninf += ninf
        self.n_nan += bad
        # Welford over finite scores only
        n_new = self.n_fin + fin
        x = torch.where(fin, s, self.mean)
        delta = x - self.mean
        self.mean = self.mean + torch.where(fin, delta / n_new.clamp(min=1), torch.zeros_like(delta))
        self.m2 = self.m2 + torch.where(fin, delta * (x - self.mean), torch.zeros_like(delta))
        self.n_fin = n_new
        # stepping stone: h * (-inf) = -inf exactly (h > 0); NaN propagates
        self.lse_f = torch.logaddexp(self.lse_f, h * s[:, :-1])
        self.lse_r = torch.logaddexp(self.lse_r, -h * s[:, 1:])

    def merge(self, other: "EvidenceAccumulator") -> "EvidenceAccumulator":
        """Statistics of both runs (same ladders and temperatures), e.g. consecutive ``sample``
        calls. Exact: Chan et al. combination of Welford moments, log-sum-exp of SS terms."""
        if (self.betas.shape != other.betas.shape or not torch.equal(self.betas, other.betas.to(self.betas))
                or (self.n_groups, self.unit_size) != (other.n_groups, other.unit_size)):
            raise ValueError("cannot merge evidence statistics of different ladders, temperatures or layouts")
        out = EvidenceAccumulator(self.betas, self.n_groups, self.unit_size)
        o = {k: (v.to(self.betas.device) if isinstance(v, Tensor) else v) for k, v in vars(other).items()}
        out.n = self.n + other.n
        out.n_ninf = self.n_ninf + o["n_ninf"]
        out.n_nan = self.n_nan + o["n_nan"]
        out.n_fin, out.mean, out.m2 = _combine(self.n_fin, self.mean, self.m2,
                                               o["n_fin"], o["mean"], o["m2"])
        out.lse_f = torch.logaddexp(self.lse_f, o["lse_f"])
        out.lse_r = torch.logaddexp(self.lse_r, o["lse_r"])
        return out

    def to_dict(self) -> dict:
        return {k: (v.cpu() if isinstance(v, Tensor) else v) for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, d: dict, device=None) -> "EvidenceAccumulator":
        out = cls(d["betas"].to(device) if device is not None else d["betas"],
                  d.get("n_groups", 1), d.get("unit_size", 1))
        for k, v in d.items():
            setattr(out, k, v.to(out.betas.device) if isinstance(v, Tensor) else v)
        return out

    def result(self) -> "EvidenceResult":
        """Estimates for the stored layout (groups, independent units)."""
        return evidence_result(self)


def _combine(na, ma, m2a, nb, mb, m2b):
    """Chan et al. parallel combination of (count, mean, M2). Empty operands are taken over
    unchanged (no arithmetic with their placeholder means, which could overflow)."""
    n = na + nb
    both = (na > 0) & (nb > 0)
    d = torch.where(both, mb - ma, torch.zeros_like(ma))
    mean = torch.where(na == 0, mb, torch.where(nb == 0, ma, ma + d * (nb / n.clamp(min=1))))
    cross = torch.where(both, (d * d) * (na * nb / n.clamp(min=1)), torch.zeros_like(ma))
    m2 = torch.where(na == 0, m2b, torch.where(nb == 0, m2a, m2a + m2b + cross))
    return n, mean, m2


@dataclass
class EvidenceResult:
    """Evidence estimates of one ``sample`` call (or merged calls). Scalars are floats when there
    is one group and tensors of shape (G,) otherwise. ``log_z`` is the primary estimate (forward
    stepping stone); ``mcse`` its Monte Carlo standard error."""
    log_z: object
    mcse: object
    log_z_ss: object
    mcse_ss: object
    log_z_ss_reverse: object  # NaN where unavailable (support mismatch)
    mcse_ss_reverse: object
    log_z_ti: object  # -inf under support mismatch
    mcse_ti: object
    log_z_ti_corrected: object
    mcse_ti_corrected: object
    betas: Tensor  # (G, K)
    score_mean: Tensor  # (G, K) mean of finite scores
    score_var: Tensor  # (G, K)
    support_mismatch: object  # bool: reference draws with zero target density were seen
    n_nonfinite_scores: int  # NaN / +inf scores (broken density): all estimates are unreliable
    n_sweeps: int
    n_units: int  # independent units per group
    log_z_units: dict = field(default_factory=dict)  # method -> (U,) per-unit estimates

    def as_dict(self) -> dict:
        return {k: v for k, v in vars(self).items()}


def _jackknife(theta_loo: Tensor) -> Tensor:
    """Leave-one-out estimates (G, U) -> jackknife standard error (G,); NaN if U < 2 or any
    leave-one-out estimate is not finite."""
    G, U = theta_loo.shape
    if U < 2:
        return torch.full((G,), float("nan"), dtype=F64, device=theta_loo.device)
    fin = torch.isfinite(theta_loo).all(1)
    m = theta_loo.mean(1, keepdim=True)
    se = ((U - 1) / U * ((theta_loo - m) ** 2).sum(1)).sqrt()
    return torch.where(fin, se, torch.full_like(se, float("nan")))


def _loo_logsumexp(x: Tensor) -> Tensor:
    """x (G, U, E) -> log sum over all units except u, for every u: (G, U, E). Prefix and suffix
    log-cumsum-exp, O(U) memory, no subtraction in the log domain."""
    G, U, E = x.shape
    ninf = torch.full((G, 1, E), NINF, dtype=x.dtype, device=x.device)
    pre = torch.cat([ninf, torch.logcumsumexp(x, 1)[:, :-1]], 1)  # sum over units < u
    suf = torch.cat([torch.logcumsumexp(x.flip(1), 1).flip(1)[:, 1:], ninf], 1)  # units > u
    return torch.logaddexp(pre, suf)


def evidence_result(acc: EvidenceAccumulator) -> EvidenceResult:
    """Estimates for the accumulator's layout. Memory O(B K): leave-one-unit-out statistics
    use prefix/suffix log-sum-exp (stepping stone) and prefix/suffix Chan combinations (TI)."""
    B, K = acc.betas.shape
    W, G = acc.unit_size, acc.n_groups
    U = B // W
    Ug = U // G
    n = acc.n
    dev = acc.betas.device
    cpu = lambda t: t.detach().cpu()  # noqa: E731

    def units(t):  # (B, ...) -> (G, Ug, W, ...)
        return t.view(G, Ug, W, *t.shape[1:])

    # ---- per-unit sufficient statistics (W ladders combined)
    lse_f_u = torch.logsumexp(units(acc.lse_f), 2)  # (G, Ug, K-1)
    lse_r_u = torch.logsumexp(units(acc.lse_r), 2)
    nf, mu, m2 = units(acc.n_fin), units(acc.mean), units(acc.m2)
    nf_u = nf.sum(2)  # (G, Ug, K)
    mu_u = (nf * mu).sum(2) / nf_u.clamp(min=1)
    m2_u = (m2 + nf * (mu - mu_u[:, :, None]) ** 2).sum(2)
    ninf_u = units(acc.n_ninf).sum(2)  # (G, Ug, K)
    betas = acc.betas.view(G, B // G, K)[:, 0]  # (G, K): ladders of a group share betas
    h = betas[:, 1:] - betas[:, :-1]  # (G, K-1)
    N_unit = n * W  # draws per slot per unit

    # ---- stepping stone: full, per unit, leave-one-unit-out
    def ss(lse_u, sign):
        full = sign * (torch.logsumexp(lse_u, 1) - math.log(N_unit * Ug)).sum(-1)  # (G,)
        per = sign * (lse_u - math.log(N_unit)).sum(-1)  # (G, Ug)
        loo = (sign * (_loo_logsumexp(lse_u) - math.log(N_unit * max(Ug - 1, 1))).sum(-1)
               if Ug >= 2 else None)
        return full, per, loo

    # ---- TI moments for subsets = all units, one unit, all but one unit. Units keep their own
    # Welford (count, mean, M2); subsets are formed with Chan combinations (prefix/suffix scans
    # for leave-one-out), which never subtract large sums: O(U) memory, no cancellation.
    def moments(n_, mean, m2_, ninf_):
        var = m2_ / (n_ - 1).clamp(min=1)
        mean = torch.where(ninf_ > 0, torch.full_like(mean, NINF), mean)  # E[s] = -inf
        return mean, var

    def ti(mean, var, corrected):
        hh = h if mean.dim() == 2 else h[:, None]
        z = (hh * (mean[..., 1:] + mean[..., :-1]) / 2).sum(-1)
        if corrected:
            z = z - (hh ** 2 * (var[..., 1:] - var[..., :-1]) / 12).sum(-1)
        return z

    zero = torch.zeros(G, K, dtype=F64, device=dev)
    pre = [(zero, zero, zero)]  # combined statistics of units < u
    for u in range(Ug):
        pre.append(_combine(*pre[-1], nf_u[:, u], mu_u[:, u], m2_u[:, u]))
    suf = [(zero, zero, zero)]  # combined statistics of units > u (built from the end)
    for u in range(Ug - 1, -1, -1):
        suf.append(_combine(nf_u[:, u], mu_u[:, u], m2_u[:, u], *suf[-1]))
    suf = suf[::-1]  # suf[u] = units >= u
    ninf_tot = ninf_u.sum(1)  # (G, K) integer-valued counts: exact subtraction
    mean_full, var_full = moments(*pre[Ug], ninf_tot)  # (G, K)
    mean_one, var_one = moments(nf_u, mu_u, m2_u, ninf_u)  # (G, Ug, K)
    if Ug >= 2:
        loo = [_combine(*pre[u], *suf[u + 1]) for u in range(Ug)]
        mean_loo, var_loo = moments(torch.stack([x[0] for x in loo], 1), torch.stack([x[1] for x in loo], 1),
                                    torch.stack([x[2] for x in loo], 1), ninf_tot[:, None] - ninf_u)
    est = {}
    for name, lse, sign in (("ss", lse_f_u, 1.0), ("ss_reverse", lse_r_u, -1.0)):
        full, per, loo = ss(lse, sign)
        se = _jackknife(loo) if loo is not None else torch.full((G,), float("nan"), dtype=F64, device=dev)
        est[name] = [full, se, per]
    for name, corr in (("ti", False), ("ti_corrected", True)):
        full = ti(mean_full, var_full, corr)
        se = (_jackknife(ti(mean_loo, var_loo, corr)) if Ug >= 2
              else torch.full((G,), float("nan"), dtype=F64, device=dev))
        est[name] = [full, se, ti(mean_one, var_one, corr)]
    mismatch = ninf_u[:, :, 0].sum(1) > 0  # (G,) reference draws with zero target density
    nan_ = torch.full((G,), float("nan"), dtype=F64, device=dev)
    # reverse SS needs supp pi_0 ⊆ supp pi_1: unavailable under support mismatch (also per unit)
    est["ss_reverse"][0] = torch.where(mismatch, nan_, est["ss_reverse"][0])
    est["ss_reverse"][1] = torch.where(mismatch, nan_, est["ss_reverse"][1])
    est["ss_reverse"][2] = torch.where(mismatch[:, None], nan_[:, None], est["ss_reverse"][2])
    if bool(acc.n_nan.sum() > 0):  # broken density: no estimate is meaningful
        est = {k: [torch.full_like(f, float("nan")), torch.full_like(se, float("nan")),
                   torch.full_like(p, float("nan"))] for k, (f, se, p) in est.items()}

    def scal(t):
        t = cpu(t)
        return float(t[0]) if G == 1 else t

    return EvidenceResult(
        log_z=scal(est["ss"][0]), mcse=scal(est["ss"][1]),
        log_z_ss=scal(est["ss"][0]), mcse_ss=scal(est["ss"][1]),
        log_z_ss_reverse=scal(est["ss_reverse"][0]), mcse_ss_reverse=scal(est["ss_reverse"][1]),
        log_z_ti=scal(est["ti"][0]), mcse_ti=scal(est["ti"][1]),
        log_z_ti_corrected=scal(est["ti_corrected"][0]), mcse_ti_corrected=scal(est["ti_corrected"][1]),
        betas=cpu(betas), score_mean=cpu(mean_full), score_var=cpu(var_full),
        support_mismatch=(bool(mismatch[0]) if G == 1 else cpu(mismatch)),
        n_nonfinite_scores=int(acc.n_nan.sum()), n_sweeps=n, n_units=Ug,
        log_z_units={k: cpu(v[2]).reshape(-1) for k, v in est.items()},
    )
