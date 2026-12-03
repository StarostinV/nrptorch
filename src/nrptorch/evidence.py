"""Log-evidence by the stepping-stone estimator, from the scores NRPT already caches.

On the geometric path pi_beta ∝ q exp(beta s) with a normalized reference q,

    log Z = log ∫ q exp(s) = sum_i log E_{pi_{beta_i}} [ exp((beta_{i+1} - beta_i) s(x)) ]

(with the prior as reference, Z is the marginal likelihood). Each factor is estimated from the
replicas at temperature i after every production sweep (forward estimate). The backward
estimate uses the replicas at temperature i+1 and the reciprocal identity

    -log Z = sum_i log E_{pi_{beta_{i+1}}} [ exp(-(beta_{i+1} - beta_i) s(x)) ].

The forward estimate of Z (not log Z) is unbiased for independent draws, so by Jensen's
inequality its log is biased low; the backward one is biased high. A gap between them larger
than their sampling spread signals too few temperatures or too few round trips.

Numerics: all accumulation is in float64 in the log domain, per (ladder, edge), with
``torch.logaddexp`` per sweep and ``torch.logsumexp`` when pooling ladders, so no exponential
is ever formed; a score of -inf (zero target density) contributes exactly -inf to the forward
terms. Draws inside one call of ``NRPT.sample`` only; nothing is stored in the sampler state.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from .state import NRPTState, ladder_params


class EvidenceAccumulator:
    """Running log-sum-exp of the forward and backward stepping-stone terms, per ladder and edge."""

    def __init__(self, state: NRPTState):
        B, K, _ = state.shape
        dev = state.x.device
        self.fwd = torch.full((B, K - 1), float("-inf"), dtype=torch.float64, device=dev)
        self.bwd = torch.full((B, K - 1), float("-inf"), dtype=torch.float64, device=dev)
        self.n = 0

    def update(self, state: NRPTState) -> None:
        betas = ladder_params(state)[0].to(torch.float64)  # (B, K)
        db = betas[:, 1:] - betas[:, :-1]  # > 0
        s = state.score.to(torch.float64)  # (B, K); slot 0 may be -inf (zero target density)
        # db * (-inf) = -inf exactly (db > 0); NaN scores propagate and are reported as NaN
        self.fwd = torch.logaddexp(self.fwd, db * s[:, :-1])
        self.bwd = torch.logaddexp(self.bwd, -db * s[:, 1:])
        self.n += 1

    def summary(self, n_groups: int = 1, unit_size: Optional[int] = None) -> dict:
        """Estimates per group, from independent units of ``unit_size`` consecutive ladders
        (ensemble blocks; 1 ladder otherwise). Keys (tensors of shape (G,), or floats when G = 1):
        log_evidence (forward), log_evidence_backward, log_evidence_se (standard error of the
        forward estimate from the spread over units; NaN with fewer than 2 units per group),
        and log_evidence_units (per-unit forward estimates, (U,))."""
        if self.n == 0:
            return {}
        B, E = self.fwd.shape
        W = unit_size or 1
        U = B // W
        G = n_groups
        fwd_u = torch.logsumexp(self.fwd.view(U, W, E), 1)  # (U, E): log sum over the unit's draws
        bwd_u = torch.logsumexp(self.bwd.view(U, W, E), 1)
        log_nw = math.log(self.n * W)
        units = (fwd_u - log_nw).sum(1)  # (U,) forward log Z per unit
        Ug = U // G
        fwd_g = torch.logsumexp(fwd_u.view(G, Ug, E), 1) - math.log(self.n * W * Ug)  # (G, E)
        bwd_g = torch.logsumexp(bwd_u.view(G, Ug, E), 1) - math.log(self.n * W * Ug)
        lz_f = fwd_g.sum(1)
        lz_b = -bwd_g.sum(1)
        ug = units.view(G, Ug)
        if Ug >= 2:
            # spread of finite unit estimates; a unit with -inf (no support found) makes it inf
            se = ug.std(1, unbiased=True) / math.sqrt(Ug)
            se = torch.where(torch.isfinite(ug).all(1), se, torch.full_like(se, float("inf")))
        else:
            se = torch.full((G,), float("nan"), dtype=torch.float64, device=units.device)
        out = dict(log_evidence=lz_f.cpu(), log_evidence_backward=lz_b.cpu(),
                   log_evidence_se=se.cpu(), log_evidence_units=units.cpu())
        if G == 1:
            for k in ("log_evidence", "log_evidence_backward", "log_evidence_se"):
                out[k] = float(out[k][0])
        return out
