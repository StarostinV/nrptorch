"""Deterministic even-odd exchange (DEO) for geometric paths.

Parity 0 pairs slots (0,1), (2,3), ...; parity 1 pairs (1,2), (3,4), ... .
For a pair (i, j=i+1) the swap log ratio is

    log_a = (beta_j - beta_i) * (s(x_i) - s(x_j))

computed from cached scores (no density evaluations). Nonfinite log ratios
that are not -inf (NaN, +inf) indicate a broken invariant (e.g. a positive
temperature holding a target-zero state); they are rejected and counted.
"""

from __future__ import annotations

import torch
from torch import Tensor


def pair_lower_indices(K: int, parity: int, device=None) -> Tensor:
    """Lower slot indices i of the disjoint pairs (i, i+1) for a parity."""
    if K < 2:
        raise ValueError("need K >= 2")
    if parity not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    return torch.arange(parity, K - 1, 2, device=device, dtype=torch.int64)


def deo_kernel(betas: Tensor, score: Tensor, log_u: Tensor, lo: Tensor):
    """Pure exchange decision.

    betas (K,) shared or (B,K) per ladder, score (B,K), log_u (B,P) with P = len(lo), lo (P,).
    Returns perm (B,K) int64 such that new_field[:, k] = field[:, perm[:, k]],
    accept (B,P) bool, log_alpha (B,P) = min(0, log_a) with nonfinite -> -inf,
    nonfinite (B,P) bool.
    """
    B, K = score.shape
    hi = lo + 1
    if log_u.shape != (B, lo.numel()):
        raise ValueError(f"log_u must have shape {(B, lo.numel())}, got {tuple(log_u.shape)}")
    dbeta = (betas[..., hi] - betas[..., lo]).to(score.dtype)  # (P,) or (B,P)
    log_a = dbeta * (score[:, lo] - score[:, hi])  # (B,P)
    nonfinite = torch.isnan(log_a) | (log_a == float("inf"))
    log_a = torch.where(nonfinite, torch.full_like(log_a, float("-inf")), log_a)
    log_alpha = log_a.clamp(max=0.0)
    accept = log_u < log_alpha
    perm = torch.arange(K, device=score.device, dtype=torch.int64).expand(B, K).clone()
    perm[:, lo] = torch.where(accept, hi.expand(B, -1), lo.expand(B, -1))
    perm[:, hi] = torch.where(accept, lo.expand(B, -1), hi.expand(B, -1))
    return perm, accept, log_alpha, nonfinite


def permute_slots(t: Tensor, perm: Tensor) -> Tensor:
    """Gather along the slot axis (dim 1) of a (B,K,...) tensor."""
    idx = perm.reshape(perm.shape + (1,) * (t.dim() - 2)).expand_as(t)
    return torch.gather(t, 1, idx)


def update_round_trips(trip_state: Tensor, round_trips: Tensor, replica_id: Tensor):
    """Per-label endpoint state machine, applied after an exchange.

    trip_state[b, label]: 0 = no reference visit yet, 1 = visited reference
    (heading to target), 2 = reached target after a reference visit.
    Observing a label at slot 0 completes a trip if its state is 2, then sets
    state 1. Observing a label at slot K-1 moves state 1 -> 2.
    """
    ref = replica_id[:, :1]
    tgt = replica_id[:, -1:]
    s_ref = trip_state.gather(1, ref)
    round_trips = round_trips + (s_ref == 2).squeeze(1).to(round_trips.dtype)
    trip_state = trip_state.scatter(1, ref, torch.ones_like(s_ref))
    s_tgt = trip_state.gather(1, tgt)
    trip_state = trip_state.scatter(1, tgt, torch.where(s_tgt == 1, torch.full_like(s_tgt, 2), s_tgt))
    return trip_state, round_trips


def masked_exchange_kernel(betas: Tensor, score: Tensor, log_u: Tensor, parity: Tensor):
    """Exchange with an independent parity per ladder (randomized-parity baseline).

    parity (B,) int64 in {0, 1}; log_u (B, K-1), one uniform per edge (only
    edges of the ladder's parity are used). Edges of one parity are disjoint,
    so the accepted transpositions commute.
    Returns perm (B,K), accept (B,K-1), log_alpha (B,K-1) (-inf off-parity),
    nonfinite (B,K-1), active (B,K-1).
    """
    B, K = score.shape
    if log_u.shape != (B, K - 1) or parity.shape != (B,):
        raise ValueError("masked exchange expects log_u (B, K-1) and parity (B,)")
    lo = torch.arange(K - 1, device=score.device, dtype=torch.int64)
    active = (lo[None, :] % 2) == parity[:, None]
    dbeta = (betas[..., 1:] - betas[..., :-1]).to(score.dtype)  # (K-1,) or (B,K-1)
    log_a = dbeta * (score[:, :-1] - score[:, 1:])
    bad = torch.isnan(log_a) | (log_a == float("inf"))
    log_a = torch.where(bad | ~active, torch.full_like(log_a, float("-inf")), log_a)
    log_alpha = log_a.clamp(max=0.0)
    accept = active & (log_u < log_alpha)
    perm = torch.arange(K, device=score.device, dtype=torch.int64).expand(B, K).clone()
    # disjoint edges: slot k takes k+1 if edge k swaps, slot k+1 takes k
    perm[:, :-1] = torch.where(accept, lo + 1, perm[:, :-1])
    perm[:, 1:] = torch.where(accept, lo, perm[:, 1:])
    return perm, accept, log_alpha, bad & active, active
