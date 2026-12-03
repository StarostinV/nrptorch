"""Warmup-only adaptation: annealing schedule, RWM step sizes, diagonal preconditioner.

Round structure (spec 6.1): warmup is split into rounds of geometrically
growing length (first_round, 2*first_round, ...); the remainder of the budget
is folded into the last round. In each round the first ``discard_frac`` of
sweeps re-equilibrate after the previous round's parameter change and are
excluded from the round's statistics.

At the end of every round except the last:
* schedule: mean edge rejection r_i = mean(1 - alpha_i) over attempts gives a
  piecewise-linear cumulative barrier Lambda(beta_i) = sum_{j<i} max(r_j, floor);
  new betas invert it at equally spaced quantiles (small-gap approximation
  r_i ~ lambda(beta_i) * dbeta_i);
* preconditioner: per-slot coordinate variances of the round's draws,
  shrunk toward ``precond_floor``; step sizes reset to the explorer's default_step(D)
  (RWM 2.38 / sqrt(D), MALA 1.65 / D^(1/6), HMC 1 / (L D^(1/4))).
The last round never changes the schedule or preconditioner, so step sizes
are tuned on the frozen production ladder.

Step sizes adapt every sweep (all rounds) by Robbins-Monro on the log scale,
log eps_k += gamma_t * (acc_k - target), gamma_t = scale / (t + 1)^kappa with
t restarting each round; acc_k is that sweep's acceptance fraction at slot k
over ladders and local steps. Bounded to [min_step, max_step].

All parameters are frozen once warmup returns; nothing here runs in sample().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .mixture import component_adapt, component_default_steps, component_targets, n_components
from .state import Diagnostics, NRPTState, accum_dtype


class ScheduleError(ValueError):
    pass


@dataclass(frozen=True)
class AdaptationConfig:
    adapt_schedule: bool = True
    adapt_step_size: bool = True
    adapt_precond: bool = True
    first_round: int = 128
    discard_frac: float = 0.25
    target_accept: float | None = None  # None: the explorer's own (RWM 0.234, MALA 0.574, HMC 0.8)
    rm_scale: float = 1.0
    rm_kappa: float = 0.6
    min_step: float = 1e-6
    max_step: float = 1e3
    barrier_floor: float = 1e-8  # per-edge floor for strict invertibility
    min_spacing: float = 1e-6  # minimum beta gap
    damping: float = 0.0  # new = (1-d) * proposed + d * old
    precond_floor: float = 1e-3
    precond_prior_n: float = 5.0  # Stan-style shrinkage weight toward precond_floor

    def __post_init__(self):
        checks = [
            (self.first_round >= 1, "first_round >= 1"),
            (0 <= self.discard_frac < 1, "0 <= discard_frac < 1"),
            (self.target_accept is None or 0 < self.target_accept < 1, "0 < target_accept < 1"),
            (self.rm_scale > 0 and 0.5 < self.rm_kappa <= 1, "rm_scale > 0, 0.5 < rm_kappa <= 1"),
            (0 < self.min_step < self.max_step, "0 < min_step < max_step"),
            (self.barrier_floor >= 0 and self.min_spacing > 0, "barrier_floor >= 0, min_spacing > 0"),
            (0 <= self.damping < 1, "0 <= damping < 1"),
            (self.precond_floor > 0 and self.precond_prior_n >= 0, "precond_floor > 0, prior_n >= 0"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ValueError(f"AdaptationConfig: need {msg}")

    def round_lengths(self, n_sweeps: int) -> list[int]:
        if n_sweeps <= 0:
            return []
        lens, n = [], self.first_round
        while sum(lens) + n <= n_sweeps:
            lens.append(n)
            n *= 2
        rem = n_sweeps - sum(lens)
        if not lens:
            return [n_sweeps]
        lens[-1] += rem
        return lens


def cumulative_barrier(betas: Tensor, rejection: Tensor, floor: float) -> Tensor:
    """Lambda at each grid point, (K,), Lambda[0] = 0."""
    inc = rejection.clamp(min=floor)
    return torch.cat([torch.zeros(1, dtype=inc.dtype), inc.cumsum(0)])


def schedule_from_barrier(betas: Tensor, rejection: Tensor, floor: float = 1e-8,
                          min_spacing: float = 1e-6, damping: float = 0.0) -> Tensor:
    """Equal-barrier ladder of the same size from per-edge rejection estimates.

    betas (K,) float64 on CPU, rejection (K-1,). Keeps the grid when the total
    barrier is zero or the estimates are not finite.
    """
    betas = betas.detach().double().cpu()
    rejection = rejection.detach().double().cpu()
    K = betas.numel()
    if rejection.shape != (K - 1,):
        raise ValueError("rejection must have shape (K-1,)")
    if not torch.isfinite(rejection).all() or float(rejection.sum()) <= 0:
        return betas.clone()
    lam = cumulative_barrier(betas, rejection, floor)
    targets = torch.linspace(0, float(lam[-1]), K, dtype=torch.float64)
    idx = torch.searchsorted(lam, targets, right=True).clamp(1, K - 1) - 1
    frac = (targets - lam[idx]) / (lam[idx + 1] - lam[idx])
    new = betas[idx] + frac.clamp(0, 1) * (betas[idx + 1] - betas[idx])
    new[0], new[-1] = 0.0, 1.0
    if damping > 0:
        new = (1 - damping) * new + damping * betas
    # enforce minimum spacing by a forward pass anchored at both ends
    if min_spacing * (K - 1) >= 1:
        raise ScheduleError(f"min_spacing {min_spacing} infeasible for K={K}")
    for i in range(1, K - 1):
        new[i] = max(float(new[i]), float(new[i - 1]) + min_spacing)
    for i in range(K - 2, 0, -1):
        new[i] = min(float(new[i]), float(new[i + 1]) - min_spacing)
    if new[1] - new[0] < min_spacing * (1 - 1e-9) or not (new.diff() > 0).all():
        raise ScheduleError("cannot satisfy strict monotone spacing")
    return new


def masked_rm_update(step: Tensor, log_step: Tensor, attempts: Tensor, accepts: Tensor, target,
                     gamma: float, cfg: AdaptationConfig, adapt: Tensor):
    """One Robbins-Monro step on log step sizes, per component (trailing axis M).

    Only entries with attempts this sweep and ``adapt`` True change; every other entry keeps
    its step size exactly (no log/exp round trip). Returns (step, log_step)."""
    acc = accepts.to(step.dtype) / attempts.clamp(min=1).to(step.dtype)
    upd = (log_step + gamma * (acc - target)).clamp(math.log(cfg.min_step), math.log(cfg.max_step))
    mask = (attempts > 0) & adapt
    return torch.where(mask, upd.exp(), step), torch.where(mask, upd, log_step)


def shrunk_variance(x_sum: Tensor, x_sq: Tensor, n: int, cfg: AdaptationConfig) -> Tensor:
    """Coordinate variances from running sums, shrunk toward ``precond_floor`` (Stan-style)."""
    mean = x_sum / n
    var = (x_sq / n - mean * mean).clamp(min=0) * n / (n - 1)
    w = n / (n + cfg.precond_prior_n)
    return (w * var + (1 - w) * cfg.precond_floor).clamp(min=cfg.precond_floor)


@dataclass
class _RoundStats:
    rej_sum: Tensor
    attempts: Tensor
    x_sum: Tensor
    x_sq: Tensor
    n: int = 0


def adaptive_warmup(sampler, state: NRPTState, n_sweeps: int, cfg: AdaptationConfig):
    """Run adaptive warmup; returns (state with frozen params and reset diagnostics, info).

    With slot-parameter groups (state.betas of shape (G,K)) every group is adapted
    from its own B/G ladders only; ungrouped state is handled as G = 1.
    """
    B, K, D = state.shape
    G = state.n_groups
    Bg = B // G
    grouped = state.grouped
    dev = state.x.device
    fd = accum_dtype(dev)

    def to_g(t):  # slot parameter -> leading group axis
        return t if grouped else t.unsqueeze(0)

    def from_g(t):
        return t if grouped else t[0]

    ex = sampler.explorer
    M = n_components(ex)
    adapt = component_adapt(ex)  # per component: tune its step size?
    if M == 1:
        target = cfg.target_accept if cfg.target_accept is not None else getattr(ex, "target_accept", 0.234)
        reset_step = ex.default_step(D) if hasattr(ex, "default_step") else 2.38 / math.sqrt(D)
    else:  # Mixture / Cycle: step sizes (..., M), one Robbins-Monro rule per component
        tg = [cfg.target_accept] * M if cfg.target_accept is not None else component_targets(ex)
        target = torch.tensor(tg, dtype=state.x.dtype, device=dev)
        reset_step = torch.tensor(component_default_steps(ex, D), dtype=state.x.dtype, device=dev)
        adapt_m = torch.tensor(adapt, device=dev)
    history = []
    lens = cfg.round_lengths(n_sweeps)
    for r, n_round in enumerate(lens):
        last = r == len(lens) - 1
        n_discard = int(cfg.discard_frac * n_round)
        st = _RoundStats(torch.zeros(G, K - 1, dtype=fd, device=dev),
                         torch.zeros(G, K - 1, dtype=torch.int64, device=dev),
                         torch.zeros(G, K, D, dtype=fd, device=dev),
                         torch.zeros(G, K, D, dtype=fd, device=dev))
        round_start = state.diagnostics
        log_step = to_g(state.step_size).log()  # (G,K) or (G,K,M)
        step_g = to_g(state.step_size)
        for t in range(n_round):
            before = state.diagnostics
            state = sampler.sweep(state)
            after = state.diagnostics
            if cfg.adapt_step_size and sampler.L > 0 and any(adapt):
                gamma = cfg.rm_scale / (t + 1) ** cfg.rm_kappa
                if M == 1:
                    acc = ((after.group_local_accepts - before.group_local_accepts)[:, 1:].to(state.x.dtype)
                           / (Bg * sampler.L))  # (G,K-1)
                    log_step = torch.cat([log_step[:, :1], log_step[:, 1:] + gamma * (acc - target)], 1)
                    log_step = log_step.clamp(math.log(cfg.min_step), math.log(cfg.max_step))
                    state = replace(state, step_size=from_g(log_step.exp()))
                else:
                    # each component from the rows that used it this sweep; none -> no update
                    s_new, l_new = masked_rm_update(
                        step_g[:, 1:], log_step[:, 1:],
                        (after.component_local_attempts - before.component_local_attempts)[:, 1:],
                        (after.component_local_accepts - before.component_local_accepts)[:, 1:],
                        target, gamma, cfg, adapt_m)
                    step_g = torch.cat([step_g[:, :1], s_new], 1)
                    log_step = torch.cat([log_step[:, :1], l_new], 1)
                    state = replace(state, step_size=from_g(step_g))
            if t >= n_discard:
                st.rej_sum += after.group_edge_rejection_sum - before.group_edge_rejection_sum
                st.attempts += after.group_edge_attempts - before.group_edge_attempts
                xs = state.x.to(fd).view(G, Bg, K, D)
                st.x_sum += xs.sum(1)
                st.x_sq += (xs * xs).sum(1)
                st.n += Bg
        # ---- end of round: host-side decisions (one sync per round)
        rej = (st.rej_sum / st.attempts.clamp(min=1)).double().cpu()  # (G,K-1)
        rej = torch.where(st.attempts.cpu() > 0, rej, torch.full_like(rej, float("nan")))
        barrier = torch.nansum(rej, 1)  # (G,)
        rec = dict(round=r, n_sweeps=n_round, betas=state.betas.double().cpu().clone(),
                   edge_rejection=from_g(rej), barrier=float(barrier.mean()),
                   step_size=state.step_size.double().cpu().clone(),
                   local_accept_rate=_round_local_accept(round_start, state.diagnostics),
                   round_trip_rate=float((state.diagnostics.round_trips - round_start.round_trips).sum())
                   / (n_round * B))
        if grouped:
            rec["group_barrier"] = barrier
        if M > 1:
            ca = (state.diagnostics.component_local_attempts - round_start.component_local_attempts).sum(0)
            cc = (state.diagnostics.component_local_accepts - round_start.component_local_accepts).sum(0)
            rec["component_local_accept_rate"] = torch.where(
                ca > 0, cc.double() / ca.clamp(min=1).double(), torch.full_like(ca, float("nan"),
                                                                                  dtype=torch.float64)).cpu()
        if not last:
            if cfg.adapt_schedule:
                old = to_g(state.betas)
                new = torch.stack([schedule_from_barrier(old[g], rej[g], cfg.barrier_floor,
                                                         cfg.min_spacing, cfg.damping) for g in range(G)])
                new_t = new.to(device=dev, dtype=state.betas.dtype)
                # spacing survives the cast up to rounding (half of min_spacing)
                if (not (new_t.diff(dim=1) >= 0.5 * cfg.min_spacing).all() or (new_t[:, 0] != 0).any()
                        or (new_t[:, -1] != 1).any()):
                    raise ScheduleError(f"adapted ladder violates min_spacing in {new_t.dtype}")
                state = replace(state, betas=from_g(new_t))
                sampler.betas = state.betas
            if cfg.adapt_precond and st.n > 1:
                pre = shrunk_variance(st.x_sum, st.x_sq, st.n, cfg)  # (G,K,D)
                pre = torch.cat([to_g(state.precond_diag)[:, :1], pre[:, 1:].to(state.x.dtype)], 1)
                if M == 1:
                    step = torch.full_like(state.step_size, reset_step) if adapt[0] else state.step_size
                else:  # components that adapt restart from their default; fixed ones keep theirs
                    step = torch.where(adapt_m, reset_step.expand_as(state.step_size), state.step_size)
                state = replace(state, precond_diag=from_g(pre), step_size=step)
        rec["new_betas"] = state.betas.double().cpu().clone()
        history.append(rec)
    sampler._check_nonfinite(state)
    final = state.diagnostics.summary(sampler.exchange)
    state = replace(state, diagnostics=Diagnostics.zeros(B, K, dev, G, M))
    return state, dict(rounds=history, final_round=history[-1] if history else None, cumulative=final)


def _round_local_accept(before: Diagnostics, after: Diagnostics) -> Tensor:
    att = (after.local_attempts - before.local_attempts).double().cpu()
    acc = (after.local_accepts - before.local_accepts).double().cpu()
    return torch.where(att > 0, acc / att.clamp(min=1), torch.full_like(att, float("nan")))
