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

    def __init__(self, betas: Tensor):
        """``betas``: (B, K) inverse temperatures of every ladder (frozen during sampling)."""
        self.betas = betas.detach().to(F64).clone()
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
    def from_state(cls, state) -> "EvidenceAccumulator":
        from .state import ladder_params
        return cls(ladder_params(state)[0])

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
        if self.betas.shape != other.betas.shape or not torch.equal(self.betas, other.betas.to(self.betas)):
            raise ValueError("cannot merge evidence statistics of different ladders/temperatures")
        out = EvidenceAccumulator(self.betas)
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
        out = cls(d["betas"].to(device) if device is not None else d["betas"])
        for k, v in d.items():
            setattr(out, k, v.to(out.betas.device) if isinstance(v, Tensor) else v)
        return out

    def result(self, n_groups: int = 1, unit_size: Optional[int] = None) -> "EvidenceResult":
        return evidence_result(self, n_groups, unit_size)


def _combine(na, ma, m2a, nb, mb, m2b):
    """Chan et al. parallel combination of (count, mean, M2); counts may be zero."""
    n = na + nb
    d = mb - ma
    w = torch.where(n > 0, nb / n.clamp(min=1), torch.zeros_like(n))
    mean = torch.where(n > 0, ma + d * w, torch.zeros_like(ma))
    m2 = m2a + m2b + torch.where(n > 0, d * d * na * nb / n.clamp(min=1), torch.zeros_like(ma))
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
    """Leave-one-out estimates (G, U) -> jackknife standard error (G,); NaN if U < 2."""
    U = theta_loo.shape[1]
    if U < 2:
        return torch.full(theta_loo.shape[:1], float("nan"), dtype=F64)
    fin = torch.isfinite(theta_loo).all(1)
    m = theta_loo.mean(1, keepdim=True)
    se = ((U - 1) / U * ((theta_loo - m) ** 2).sum(1)).sqrt()
    return torch.where(fin, se, torch.full_like(se, float("nan")))


def evidence_result(acc: EvidenceAccumulator, n_groups: int = 1,
                    unit_size: Optional[int] = None) -> EvidenceResult:
    B, K = acc.betas.shape
    W = unit_size or 1
    G = n_groups
    U = B // W
    Ug = U // G
    n = acc.n
    cpu = lambda t: t.detach().cpu()  # noqa: E731
    # ---- per-unit statistics (combine the W ladders of each unit)
    def units(t):
        return t.view(G, Ug, W, *t.shape[1:])

    lse_f_u = torch.logsumexp(units(acc.lse_f), 2)  # (G, Ug, K-1)
    lse_r_u = torch.logsumexp(units(acc.lse_r), 2)
    nf, mu, m2 = (units(acc.n_fin), units(acc.mean), units(acc.m2))
    nf_u, mu_u, m2_u = nf.sum(2), (nf * mu).sum(2) / nf.sum(2).clamp(min=1), None
    m2_u = (m2 + nf * (mu - mu_u[:, :, None]) ** 2).sum(2)  # (G, Ug, K)
    ninf_u = units(acc.n_ninf).sum(2)  # (G, Ug, K)
    nan_any = bool(acc.n_nan.sum() > 0)
    betas = acc.betas.view(G, B // G, K)[:, 0]  # (G, K): ladders of a group share betas
    h = betas[:, 1:] - betas[:, :-1]  # (G, K-1)
    N_unit = n * W  # draws per slot per unit

    def ss(lse, sign, keep):  # lse (G, M, K-1) summed over units in `keep` (G, M, Ug) mask
        pooled = torch.logsumexp(lse[:, None] + torch.where(keep, 0.0, NINF)[..., None], 2)  # (G,M,K-1)
        cnt = keep.sum(2).to(F64) * N_unit  # (G, M)
        return sign * (pooled - torch.log(cnt)[..., None]).sum(-1)

    def ti(keep, corrected):
        w = keep.to(F64)[..., None]  # (G, M, Ug, 1)
        n_ = (w * nf_u[:, None]).sum(2)  # (G, M, K)
        mean = (w * nf_u[:, None] * mu_u[:, None]).sum(2) / n_.clamp(min=1)
        m2_ = (w * (m2_u[:, None] + nf_u[:, None] * (mu_u[:, None] - mean[:, :, None]) ** 2)).sum(2)
        var = m2_ / (n_ - 1).clamp(min=1)
        ninf_any = (w * ninf_u[:, None]).sum(2) > 0  # (G, M, K)
        mean = torch.where(ninf_any, torch.full_like(mean, NINF), mean)  # E[s] = -inf
        hh = h[:, None]
        z = (hh * (mean[..., 1:] + mean[..., :-1]) / 2).sum(-1)
        if corrected:
            z = z - (hh ** 2 * (var[..., 1:] - var[..., :-1]) / 12).sum(-1)
        return z, mean, var

    eye = torch.eye(Ug, dtype=torch.bool, device=acc.betas.device)
    all_ = torch.ones(G, 1, Ug, dtype=torch.bool, device=acc.betas.device)
    loo = (~eye)[None].expand(G, Ug, Ug)
    one = eye[None].expand(G, Ug, Ug)  # each unit alone
    out = {}
    est = {}
    for name, fn in (("ss", lambda k: ss(lse_f_u, 1.0, k)),
                     ("ss_reverse", lambda k: ss(lse_r_u, -1.0, k)),
                     ("ti", lambda k: ti(k, False)[0]),
                     ("ti_corrected", lambda k: ti(k, True)[0])):
        full = fn(all_)[:, 0]  # (G,)
        se = _jackknife(fn(loo)) if Ug >= 2 else torch.full((G,), float("nan"), dtype=F64)
        est[name] = (full, se, fn(one).reshape(-1))
    _, mean_g, var_g = ti(all_, False)
    mismatch = (ninf_u[:, :, 0].sum(1) > 0)  # (G,) reference draws with zero target density
    # reverse SS needs supp pi_0 ⊆ supp pi_1: unavailable under support mismatch
    for i in ("ss_reverse",):
        full, se, per = est[i]
        bad = mismatch
        est[i] = (torch.where(bad, torch.full_like(full, float("nan")), full),
                  torch.where(bad, torch.full_like(se, float("nan")), se), per)
    if nan_any:
        est = {k: (torch.full_like(f, float("nan")), torch.full_like(s, float("nan")), p)
               for k, (f, s, p) in est.items()}

    def scal(t):
        t = cpu(t)
        return float(t[0]) if G == 1 else t

    return EvidenceResult(
        log_z=scal(est["ss"][0]), mcse=scal(est["ss"][1]),
        log_z_ss=scal(est["ss"][0]), mcse_ss=scal(est["ss"][1]),
        log_z_ss_reverse=scal(est["ss_reverse"][0]), mcse_ss_reverse=scal(est["ss_reverse"][1]),
        log_z_ti=scal(est["ti"][0]), mcse_ti=scal(est["ti"][1]),
        log_z_ti_corrected=scal(est["ti_corrected"][0]), mcse_ti_corrected=scal(est["ti_corrected"][1]),
        betas=cpu(betas), score_mean=cpu(mean_g[:, 0]), score_var=cpu(var_g[:, 0]),
        support_mismatch=(bool(mismatch[0]) if G == 1 else cpu(mismatch)),
        n_nonfinite_scores=int(acc.n_nan.sum()), n_sweeps=n, n_units=Ug,
        log_z_units={k: cpu(v[2]) for k, v in est.items()},
    )
