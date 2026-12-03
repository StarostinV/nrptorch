"""Untempered many-chain sampler: any local explorer at the target alone (beta = 1).

The baseline every NRPT comparison holds the kernel fixed against (NRPT(X) vs untempered X),
and the right sampler for unimodal targets, where tempering spends evaluations away from the
target (README, "Unimodal targets"). Same contracts as ``NRPT``: (N, D) -> (N,) densities via a
``GeometricPath`` (only its target, log q + s, is used here; the reference supplies initial
draws), slot-parameter groups, warmup-only adaptation with the same rules, nonfinite policy,
RNG streams, thinning keyed on the global sweep index, exact checkpoint/resume.

State: C chains in G contiguous groups of C/G (chain c in group c // (C/G)); each group has its
own step size (G,) or (G, M) for Mixture/Cycle, and diagonal preconditioner (G, D). With an
ensemble explorer, each block of W consecutive chains (within one group) is an ensemble.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Optional

import torch
from torch import Tensor

from .adaptation import AdaptationConfig, masked_rm_update, shrunk_variance
from .mixture import (component_adapt, component_default_steps, component_targets, n_components, run_local,
                      tuning_signature)
from .paths import GeometricPath, ShapeError
from .sampler import NonFiniteError, RNGStreams, SampleResult, check_ensemble_size
from .state import accum_dtype


@dataclass(frozen=True)
class UntemperedDiagnostics:
    n_sweeps: int
    local_attempts: Tensor  # (G,M) int64: (chain, local step) pairs per component
    local_accepts: Tensor  # (G,M) int64
    nonfinite_local: Tensor  # () int64: NaN/+inf proposals (rejected)

    @staticmethod
    def zeros(G: int, M: int, device) -> "UntemperedDiagnostics":
        z = dict(dtype=torch.int64, device=device)
        return UntemperedDiagnostics(0, torch.zeros(G, M, **z), torch.zeros(G, M, **z), torch.zeros((), **z))

    def minus(self, other: "UntemperedDiagnostics") -> "UntemperedDiagnostics":
        return UntemperedDiagnostics(self.n_sweeps - other.n_sweeps,
                                     self.local_attempts - other.local_attempts,
                                     self.local_accepts - other.local_accepts,
                                     self.nonfinite_local - other.nonfinite_local)

    def summary(self) -> dict:
        att = self.local_attempts.double().cpu()
        rate = torch.where(att > 0, self.local_accepts.double().cpu() / att.clamp(min=1),
                           torch.full_like(att, float("nan")))
        out = dict(n_sweeps=self.n_sweeps, nonfinite_local=int(self.nonfinite_local),
                   local_accept_rate=float(self.local_accepts.sum()) / max(int(self.local_attempts.sum()), 1))
        G, M = att.shape
        if G > 1:
            out["group_local_accept_rate"] = (self.local_accepts.sum(1).double().cpu()
                                              / att.sum(1).clamp(min=1))
        if M > 1:
            out["component_local_accept_rate"] = rate  # (G,M)
        return out


@dataclass(frozen=True)
class UntemperedState:
    x: Tensor  # (C,D)
    log_q: Tensor  # (C,)
    score: Tensor  # (C,)
    step_size: Tensor  # (G,) or (G,M)
    precond_diag: Tensor  # (G,D)
    sweep_index: int
    diagnostics: UntemperedDiagnostics

    def replace(self, **kw) -> "UntemperedState":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "diagnostics"}
        d["diagnostics"] = {f.name: getattr(self.diagnostics, f.name) for f in fields(UntemperedDiagnostics)}
        return d

    @staticmethod
    def from_dict(d: dict, device=None) -> "UntemperedState":
        def mv(v):
            if not isinstance(v, Tensor):
                return v
            v = v.detach()
            return v.to(device) if device is not None else v
        diag = UntemperedDiagnostics(**{k: mv(v) for k, v in d["diagnostics"].items()})
        return UntemperedState(diagnostics=diag, **{k: mv(v) for k, v in d.items() if k != "diagnostics"})


class Untempered:
    """C chains of one local explorer (or a Mixture/Cycle) at the target.

    ``n_groups = G > 1`` needs a grouped path (``f(x, group)``) and gives every group its own
    target, step sizes and preconditioner. ``ensemble_size = W`` is required for ensemble
    explorers (StretchMove, DEMove) and must divide C/G; ``result.independent_units()`` then
    returns ensemble-mean traces for R-hat/ESS.
    """

    def __init__(self, path: GeometricPath, explorer, n_chains: int, n_groups: int = 1,
                 ensemble_size: Optional[int] = None, n_local_steps: int = 1, nonfinite: str = "count",
                 device="cpu", dtype: torch.dtype = torch.float32, seed: int = 0):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if n_chains < 1 or n_local_steps < 1:
            raise ValueError("need n_chains >= 1 and n_local_steps >= 1")
        if n_groups < 1 or n_chains % n_groups:
            raise ValueError("n_groups must divide n_chains")
        if (n_groups > 1) != bool(getattr(path, "grouped", False)):
            raise ValueError("n_groups > 1 needs a grouped path, and a grouped path needs n_groups > 1")
        if nonfinite not in ("count", "raise"):
            raise ValueError("nonfinite must be 'count' or 'raise'")
        self.W = check_ensemble_size(explorer, ensemble_size, n_chains, n_groups)
        self.path, self.explorer = path, explorer
        self.C, self.G, self.L = n_chains, n_groups, n_local_steps
        self.M = n_components(explorer)
        self.dtype, self.nonfinite, self.seed = dtype, nonfinite, seed
        self.rng = RNGStreams(seed, self.device)

    # ----------------------------------------------------------------- helpers
    def _group_rows(self) -> Optional[Tensor]:
        if self.G == 1:
            return None
        return torch.arange(self.C, device=self.device) // (self.C // self.G)

    def _rows(self, t: Tensor) -> Tensor:
        """Per-group parameter (G, ...) -> per-chain rows (C, ...)."""
        return t.repeat_interleave(self.C // self.G, 0)

    def _layout(self):
        return (self.C // self.W, self.W, 1) if self.W is not None else None

    # ------------------------------------------------------------------- init
    @torch.no_grad()
    def initialize(self, x0: Optional[Tensor] = None, max_retries: int = 100) -> UntemperedState:
        """Initial chains from reference draws (default; redrawn while the target density is
        not finite, at most ``max_retries`` times) or explicit x0 (C, D), which must be valid."""
        C, G = self.C, self.G
        g = self.rng["init"]
        grow = self._group_rows()
        if x0 is None:
            x = self.path.sample_reference(C, generator=g, device=self.device, dtype=self.dtype)
        else:
            x = (x0.detach().to(device=self.device, dtype=self.dtype) if isinstance(x0, Tensor)
                 else torch.as_tensor(x0, device=self.device, dtype=self.dtype))
            if x.dim() != 2 or x.shape[0] != C:
                raise ShapeError(f"x0 must have shape ({C}, D), got {tuple(x.shape)}")
        D = x.shape[1]
        if self.W is not None and self.W < 2 * D:
            raise ValueError(f"ensemble_size {self.W} < 2 * D = {2 * D}: each half must span the space")
        self._check_span(x)
        lq, sc = self.path.components(x, grow)
        for attempt in range(max_retries + 1):
            bad = ~torch.isfinite(GeometricPath.tempered(lq, sc, torch.ones_like(lq)))
            if not bad.any():
                break
            if x0 is not None or attempt == max_retries:
                raise ValueError(f"initialization has {int(bad.sum())} chain(s) with nonfinite target density")
            xn = self.path.sample_reference(int(bad.sum()), generator=g, device=self.device, dtype=self.dtype)
            lqn, scn = self.path.components(xn, grow[bad] if grow is not None else None)
            x, lq, sc = x.clone(), lq.clone(), sc.clone()
            x[bad], lq[bad], sc[bad] = xn, lqn, scn
        # one slot: the explorer's per-slot step sizes with K = 1 -> (1,) or (1, M)
        step = self.explorer.initial_step_size(1, self.device, self.dtype)[0]
        step = step.expand(G, *step.shape).clone()
        pre = torch.ones(G, D, device=self.device, dtype=self.dtype)
        return UntemperedState(x=x, log_q=lq, score=sc, step_size=step, precond_diag=pre, sweep_index=0,
                               diagnostics=UntemperedDiagnostics.zeros(G, self.M, self.device))

    def _check_span(self, x: Tensor) -> None:
        """Stretch and DE proposals stay in the affine span of an ensemble's walkers. When every
        component is an ensemble move, an ensemble that starts in a lower-dimensional span can
        never leave it (DE even reports acceptance 1): reject such starts."""
        comps = getattr(self.explorer, "components", [self.explorer])
        weights = getattr(self.explorer, "weights", [1.0] * len(comps))  # Cycle: every component runs
        live = [c for c, w in zip(comps, weights) if w > 0]
        if self.W is None or not all(getattr(c, "ensemble", False) for c in live):
            return
        D = x.shape[1]
        xe = x.reshape(self.C // self.W, self.W, D).double()
        rank = torch.linalg.matrix_rank(xe - xe.mean(1, keepdim=True))
        if (rank < D).any():
            raise ValueError(f"{int((rank < D).sum())} ensemble(s) start in an affine span of dimension < D; "
                             "ensemble moves cannot leave it (start from reference draws or add a "
                             "non-ensemble component)")

    # ----------------------------------------------------------------- sweeps
    def draw_randomness(self, state: UntemperedState) -> tuple:
        C, D = state.x.shape
        kw = dict(layout=self._layout()) if getattr(self.explorer, "ensemble", False) else {}
        return tuple(self.explorer.draw(C, D, self.rng["local"], self.device, self.dtype, **kw)
                     for _ in range(self.L))

    @torch.no_grad()
    def sweep_kernel(self, state: UntemperedState, rand: tuple) -> UntemperedState:
        """Deterministic sweep (L local steps) given its randomness."""
        C, D = state.x.shape
        beta = torch.ones(C, device=state.x.device, dtype=state.x.dtype)
        x, lq, sc, att, acc, n_bad = run_local(
            self.path, self.explorer, state.x, state.log_q, state.score, beta,
            self._rows(state.step_size), self._rows(state.precond_diag), rand, self._group_rows(),
            self._layout())
        G = self.G
        dg = state.diagnostics
        dg = UntemperedDiagnostics(dg.n_sweeps + 1,
                                   dg.local_attempts + att.view(G, C // G, -1).sum(1),
                                   dg.local_accepts + acc.view(G, C // G, -1).sum(1),
                                   dg.nonfinite_local + n_bad)
        return replace(state, x=x, log_q=lq, score=sc, sweep_index=state.sweep_index + 1, diagnostics=dg)

    @torch.no_grad()
    def sweep(self, state: UntemperedState) -> UntemperedState:
        return self.sweep_kernel(state, self.draw_randomness(state))

    def _check_nonfinite(self, state: UntemperedState) -> None:
        if self.nonfinite == "raise" and int(state.diagnostics.nonfinite_local):
            raise NonFiniteError(f"nonfinite densities: {int(state.diagnostics.nonfinite_local)} local "
                                 f"proposals (by sweep {state.sweep_index})")

    def _reset(self, state):
        return replace(state, diagnostics=UntemperedDiagnostics.zeros(self.G, self.M, self.device))

    # ------------------------------------------------------------- warmup
    @torch.no_grad()
    def warmup(self, state: UntemperedState, n_sweeps: int, adapt_local: bool = False,
               adaptation: Optional[AdaptationConfig] = None):
        """Run sweeps and discard draws; returns (state with reset diagnostics, info).

        ``adapt_local`` (or an ``AdaptationConfig``; its schedule fields are ignored) tunes step
        sizes by Robbins-Monro toward each component's target acceptance and the per-group
        diagonal preconditioner, with NRPT's round structure. Frozen when warmup returns."""
        if adaptation is None and adapt_local:
            adaptation = AdaptationConfig(adapt_schedule=False)
        before = state.diagnostics
        if adaptation is None:
            for _ in range(n_sweeps):
                state = self.sweep(state)
            self._check_nonfinite(state)
            return self._reset(state), state.diagnostics.minus(before).summary()
        cfg = adaptation
        C, D = state.x.shape
        G, Cg, M = self.G, self.C // self.G, self.M
        dev, dt, fd = state.x.device, state.x.dtype, accum_dtype(state.x.device)
        adapt = component_adapt(self.explorer)
        tg = [cfg.target_accept] * M if cfg.target_accept is not None else component_targets(self.explorer)
        target = torch.tensor(tg, dtype=dt, device=dev)
        adapt_m = torch.tensor(adapt, device=dev)
        reset = torch.tensor(component_default_steps(self.explorer, D), dtype=dt, device=dev)
        squeeze = state.step_size.dim() == 1  # single explorer: (G,), handled as (G,1)
        history = []
        lens = cfg.round_lengths(n_sweeps)
        for r, n_round in enumerate(lens):
            last = r == len(lens) - 1
            n_discard = int(cfg.discard_frac * n_round)
            x_sum = torch.zeros(G, D, dtype=fd, device=dev)
            x_sq = torch.zeros(G, D, dtype=fd, device=dev)
            n = 0
            round_start = state.diagnostics
            step = state.step_size.view(G, M)
            log_step = step.log()
            for t in range(n_round):
                b4 = state.diagnostics
                state = self.sweep(state)
                if cfg.adapt_step_size and any(adapt):
                    gamma = cfg.rm_scale / (t + 1) ** cfg.rm_kappa
                    step, log_step = masked_rm_update(
                        step, log_step, state.diagnostics.local_attempts - b4.local_attempts,
                        state.diagnostics.local_accepts - b4.local_accepts, target, gamma, cfg, adapt_m)
                    state = replace(state, step_size=step[:, 0] if squeeze else step)
                if t >= n_discard:
                    xs = state.x.to(fd).view(G, Cg, D)
                    x_sum += xs.sum(1)
                    x_sq += (xs * xs).sum(1)
                    n += Cg
            d = state.diagnostics.minus(round_start)
            history.append(dict(round=r, n_sweeps=n_round, step_size=state.step_size.double().cpu().clone(),
                                local_accept_rate=d.summary()["local_accept_rate"],
                                component_accept=torch.where(  # NaN = never attempted this round
                                    d.local_attempts > 0, d.local_accepts.double() / d.local_attempts.clamp(min=1),
                                    torch.full(d.local_attempts.shape, float("nan"), dtype=torch.float64,
                                               device=dev)).cpu()))
            if not last and cfg.adapt_precond and n > 1:
                pre = shrunk_variance(x_sum, x_sq, n, cfg).to(dt)
                step = torch.where(adapt_m, reset.expand(G, M), state.step_size.view(G, M))
                state = replace(state, precond_diag=pre, step_size=step[:, 0] if squeeze else step)
        self._check_nonfinite(state)
        cumulative = state.diagnostics.minus(before).summary()
        return self._reset(state), dict(rounds=history, final_round=history[-1] if history else None,
                                        cumulative=cumulative)

    # ------------------------------------------------------------- sampling
    def sample(self, state: UntemperedState, n_sweeps: int, thin: int = 1, store_device=None) -> SampleResult:
        """Run n_sweeps sweeps, keeping all chains after every sweep whose global ``sweep_index``
        is a multiple of ``thin``. ``result.samples`` has shape (S, C, D)."""
        if thin < 1:
            raise ValueError("thin must be >= 1")
        C, D = state.x.shape
        i0 = state.sweep_index
        S = (i0 + n_sweeps) // thin - i0 // thin
        out = torch.empty(S, C, D, dtype=self.dtype, device=store_device or self.device)
        before = state.diagnostics
        s = 0
        for _ in range(n_sweeps):
            state = self.sweep(state)
            if state.sweep_index % thin == 0:
                out[s].copy_(state.x)
                s += 1
        self._check_nonfinite(state)
        return SampleResult(samples=out, state=state, diagnostics=state.diagnostics.minus(before).summary(),
                            ensemble_size=self.W, n_groups=self.G)

    def reset_diagnostics(self, state: UntemperedState) -> UntemperedState:
        return self._reset(state)

    # ------------------------------------------------------------ checkpoint
    def config(self) -> dict:
        return dict(C=self.C, G=self.G, L=self.L, W=self.W, seed=self.seed, dtype=str(self.dtype),
                    explorer=getattr(self.explorer, "name", None),
                    explorer_config=(self.explorer.config() if hasattr(self.explorer, "config") else None),
                    tuning=tuning_signature(self.explorer))

    def checkpoint(self, state: UntemperedState) -> dict:
        return dict(kind="untempered", version=1, config=self.config(), state=state.to_dict(),
                    rng=self.rng.get_state())

    def restore(self, ckpt: dict) -> UntemperedState:
        if ckpt.get("kind") != "untempered" or ckpt.get("version") != 1:
            raise ValueError("not an Untempered version-1 checkpoint")
        cfg, mine = ckpt["config"], self.config()
        for k in ("C", "G", "L", "W", "dtype", "explorer", "explorer_config", "tuning"):
            if cfg[k] != mine[k]:
                raise ValueError(f"checkpoint {k}={cfg[k]!r} incompatible with sampler {mine[k]!r}")
        self.rng.set_state(ckpt["rng"])
        return UntemperedState.from_dict(ckpt["state"], device=self.device)
