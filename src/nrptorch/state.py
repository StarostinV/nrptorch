"""State containers.

Shapes: B independent ladders, K temperature slots, D unconstrained coordinates.

Traveling fields (move with a replica under exchange): ``x``, ``log_q``,
``score``, ``replica_id``. Slot fields (stay with the temperature slot):
``betas``, ``step_size``, ``precond_diag``. Diagnostics live in the state so a
checkpoint of the state is resumable.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Optional

import torch
from torch import Tensor


def accum_dtype(device: torch.device) -> torch.dtype:
    """Float dtype for statistic accumulators (float64 where supported)."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


@dataclass(frozen=True)
class Diagnostics:
    n_sweeps: int
    edge_attempts: Tensor  # (K-1,) int64, summed over ladders
    edge_accepts: Tensor  # (K-1,) int64, binary accepts
    edge_accept_prob_sum: Tensor  # (K-1,) float, sum of alpha
    edge_rejection_sum: Tensor  # (K-1,) float, sum of 1 - alpha = -expm1(log alpha)
    local_attempts: Tensor  # (K,) int64 (slot 0 is refreshed, never explored)
    local_accepts: Tensor  # (K,) int64
    nonfinite_local: Tensor  # () int64: NaN/+inf proposals
    nonfinite_exchange: Tensor  # () int64: NaN/+inf exchange log ratios
    nonfinite_reference: Tensor  # () int64: refresh draws with nonfinite log_q or NaN/+inf score
    trip_state: Tensor  # (B,K) int64, indexed by replica label (not slot)
    round_trips: Tensor  # (B,) int64, completed reference->target->reference trips
    # per-group statistics (G = number of slot-parameter groups; G = 1 when ungrouped)
    group_edge_attempts: Tensor  # (G,K-1) int64
    group_edge_rejection_sum: Tensor  # (G,K-1) float
    group_local_attempts: Tensor  # (G,K) int64
    group_local_accepts: Tensor  # (G,K) int64
    # per local-kernel component (M = 1 for a single explorer; Mixture/Cycle: M components).
    # attempts count the (row, local step) pairs on which the component ran.
    component_local_attempts: Tensor  # (G,K,M) int64
    component_local_accepts: Tensor  # (G,K,M) int64

    @staticmethod
    def zeros(B: int, K: int, device, G: int = 1, M: int = 1) -> "Diagnostics":
        i64 = dict(dtype=torch.int64, device=device)
        f = dict(dtype=accum_dtype(device), device=device)
        return Diagnostics(
            n_sweeps=0,
            edge_attempts=torch.zeros(K - 1, **i64),
            edge_accepts=torch.zeros(K - 1, **i64),
            edge_accept_prob_sum=torch.zeros(K - 1, **f),
            edge_rejection_sum=torch.zeros(K - 1, **f),
            local_attempts=torch.zeros(K, **i64),
            local_accepts=torch.zeros(K, **i64),
            nonfinite_local=torch.zeros((), **i64),
            nonfinite_exchange=torch.zeros((), **i64),
            nonfinite_reference=torch.zeros((), **i64),
            trip_state=torch.zeros(B, K, **i64),
            round_trips=torch.zeros(B, **i64),
            group_edge_attempts=torch.zeros(G, K - 1, **i64),
            group_edge_rejection_sum=torch.zeros(G, K - 1, **f),
            group_local_attempts=torch.zeros(G, K, **i64),
            group_local_accepts=torch.zeros(G, K, **i64),
            component_local_attempts=torch.zeros(G, K, M, **i64),
            component_local_accepts=torch.zeros(G, K, M, **i64),
        )

    def summary(self, exchange: str = "deo") -> dict:
        """Host-side summary (synchronizes; call outside hot loops).

        Round-trip convention: a label's trip starts when it is observed at
        slot 0 after an exchange, passes through slot K-1, and completes on
        its next observation at slot 0. Only completed trips are counted.
        ``round_trip_rate`` = completed trips / (sweeps * ladders), i.e. trips
        per sweep per ladder summed over the K labels of a ladder.
        ``predicted_round_trip_rate`` (DEO only) is the idealized-exploration formula
        1 / (2 + 2 * sum_i r_i / (1 - r_i)) with r_i the mean edge rejection; the key
        is absent (not NaN) for the reversible baseline or when any edge has no
        finite rejection estimate.
        """
        att = self.edge_attempts.double().cpu()
        safe = att.clamp(min=1)
        r = (self.edge_rejection_sum.double().cpu() / safe)
        r = torch.where(att > 0, r, torch.full_like(r, float("nan")))
        latt = self.local_attempts.double().cpu()
        B = self.round_trips.numel()
        n = max(self.n_sweeps, 1)
        out = dict(
            n_sweeps=self.n_sweeps,
            edge_attempts=self.edge_attempts.cpu(),
            edge_accept_rate=(self.edge_accepts.double().cpu() / safe),
            edge_mean_accept_prob=(self.edge_accept_prob_sum.double().cpu() / safe),
            edge_rejection=r,
            barrier_estimate=float(torch.nansum(r)),
            local_accept_rate=torch.where(
                latt > 0, self.local_accepts.double().cpu() / latt.clamp(min=1),
                torch.full_like(latt, float("nan"))),
            nonfinite_local=int(self.nonfinite_local),
            nonfinite_exchange=int(self.nonfinite_exchange),
            nonfinite_reference=int(self.nonfinite_reference),
            round_trips_per_ladder=self.round_trips.cpu(),
            round_trip_rate=float(self.round_trips.sum()) / (n * B),
        )
        M = self.component_local_attempts.shape[-1]
        if M > 1:
            ca = self.component_local_attempts.sum(0).double().cpu()  # (K,M)
            out["component_local_accept_rate"] = torch.where(
                ca > 0, self.component_local_accepts.sum(0).double().cpu() / ca.clamp(min=1),
                torch.full_like(ca, float("nan")))
            out["component_local_attempts"] = self.component_local_attempts.sum(0).cpu()
        G = self.group_edge_attempts.shape[0]
        if exchange == "deo" and torch.isfinite(r).all() and G == 1:
            out["predicted_round_trip_rate"] = float(1.0 / (2.0 + 2.0 * (r / (1 - r)).sum()))
        if G > 1:
            ga = self.group_edge_attempts.double().cpu()
            gr = self.group_edge_rejection_sum.double().cpu() / ga.clamp(min=1)
            gr = torch.where(ga > 0, gr, torch.full_like(gr, float("nan")))
            out["group_edge_rejection"] = gr  # (G, K-1)
            out["group_barrier_estimate"] = torch.nansum(gr, 1)  # (G,)
            Bg = B // G
            out["group_round_trip_rate"] = self.round_trips.cpu().view(G, Bg).sum(1).double() / (n * Bg)
            if exchange == "deo" and torch.isfinite(gr).all():
                # the formula is nonlinear in r: predict per group, then average
                pred = 1.0 / (2.0 + 2.0 * (gr / (1 - gr)).sum(1))
                out["group_predicted_round_trip_rate"] = pred
                out["predicted_round_trip_rate"] = float(pred.mean())
        return out


@dataclass(frozen=True)
class NRPTState:
    x: Tensor  # (B,K,D)
    log_q: Tensor  # (B,K)
    score: Tensor  # (B,K)
    replica_id: Tensor  # (B,K) int64
    betas: Tensor  # (K,), or (G,K) with G slot-parameter groups (ladder b in group b // (B/G))
    step_size: Tensor  # (K,) or (G,K); trailing component axis (..., M) for Mixture/Cycle
    precond_diag: Tensor  # (K,D) or (G,K,D): diagonal of the RWM proposal covariance
    parity: int  # exchange parity of the NEXT sweep (0 or 1)
    sweep_index: int
    diagnostics: Diagnostics

    @property
    def shape(self) -> tuple[int, int, int]:
        B, K, D = self.x.shape
        return B, K, D

    @property
    def n_groups(self) -> int:
        return self.betas.shape[0] if self.betas.dim() == 2 else 1

    @property
    def grouped(self) -> bool:
        return self.betas.dim() == 2

    def replace(self, **kw) -> "NRPTState":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "diagnostics"}
        d["diagnostics"] = {f.name: getattr(self.diagnostics, f.name) for f in fields(Diagnostics)}
        return d

    @staticmethod
    def from_dict(d: dict, device=None) -> "NRPTState":
        def mv(v):
            if not isinstance(v, Tensor):
                return v
            v = v.detach()
            return v.to(device) if device is not None else v
        diag = Diagnostics(**{k: mv(v) for k, v in d["diagnostics"].items()})
        kw = {k: mv(v) for k, v in d.items() if k != "diagnostics"}
        return NRPTState(diagnostics=diag, **kw)


def ladder_params(state: "NRPTState"):
    """(B,K) betas, (B,K) or (B,K,M) step sizes, (B,K,D) preconditioners for every ladder."""
    B, K, D = state.shape
    if not state.grouped:
        return (state.betas.expand(B, K), state.step_size.expand(B, *state.step_size.shape),
                state.precond_diag.expand(B, K, D))
    G = state.n_groups
    r = B // G
    return (state.betas.repeat_interleave(r, 0), state.step_size.repeat_interleave(r, 0),
            state.precond_diag.repeat_interleave(r, 0))


def group_index(B: int, G: int, device) -> Optional[Tensor]:
    """(B,) group of each ladder, or None when ungrouped (G = 1)."""
    if G == 1:
        return None
    return torch.arange(B, device=device) // (B // G)
