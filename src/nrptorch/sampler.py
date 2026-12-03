"""NRPT orchestration.

One sweep = (exact reference refresh at slot 0 + L local steps at slots 1..K-1)
followed by one exchange at the current parity. One cycle = two sweeps. Under
``exchange="deo"`` parity alternates deterministically and persists across
chunk boundaries, warmup and checkpoint/resume. ``exchange="reversible"`` is
the randomized-parity baseline (independent fair coin per ladder and sweep,
so ladders stay independent) with the identical local kernel.

The per-sweep transition is split into ``draw_randomness`` (all random draws)
and the pure ``sweep_kernel`` (deterministic given the draws), so the kernel
can be checked against a scalar reference and across devices.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import torch
from torch import Tensor

from .evidence import EvidenceAccumulator
from .exchange import (deo_kernel, masked_exchange_kernel, pair_lower_indices, permute_slots,
                       update_round_trips)
from .mixture import historical_tuning, n_components, run_local, tuning_signature
from .paths import GeometricPath, ShapeError
from .state import Diagnostics, NRPTState, group_index, ladder_params


class NonFiniteError(RuntimeError):
    pass


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF


class RNGStreams:
    """Separate device generators for initialization, reference refresh, local
    proposals and exchanges (incl. the randomized-parity coins)."""

    NAMES = ("init", "reference", "local", "exchange")

    def __init__(self, seed: int, device):
        self.seed = seed
        self.gens = {}
        for i, name in enumerate(self.NAMES):
            g = torch.Generator(device=device)
            g.manual_seed(_splitmix64(seed * 8 + i))
            self.gens[name] = g

    def __getitem__(self, name) -> torch.Generator:
        return self.gens[name]

    def get_state(self) -> dict:
        return {k: g.get_state() for k, g in self.gens.items()}

    def set_state(self, st: dict) -> None:
        for k, g in self.gens.items():
            g.set_state(st[k])


@dataclass(frozen=True)
class SweepRandomness:
    parity: Any  # int (DEO, shared) or (B,) int64 tensor (randomized parity, per ladder)
    x_ref: Tensor  # (B,D) exact reference draws for slot 0
    local: tuple  # L explorer-specific random tuples for the (B*(K-1)) explored rows
    log_u_exchange: Tensor  # (B,P) for int parity, (B,K-1) for per-ladder parity


@dataclass(frozen=True)
class SampleResult:
    samples: Tensor  # (S,B,D) cold-slot draws (or (S,C,D) chains for Untempered)
    state: Any  # resumable final state
    diagnostics: dict  # host summary for this call's sweeps
    ensemble_size: Optional[int] = None  # W when an ensemble explorer couples blocks of W ladders
    n_groups: int = 1  # G targets; units of different groups sample different targets
    evidence: Any = None  # EvidenceResult of this call (None for zero sweeps)
    evidence_stats: Any = None  # EvidenceAccumulator: merge across calls, then .result(G, W)

    def independent_units(self) -> Tensor:
        """Draws of mutually independent units for R-hat/ESS: the samples themselves, or with an
        ensemble explorer the (S, B/W, D) ensemble-mean traces (walkers of one ensemble are not
        independent chains). Units are ordered group by group (contiguous blocks of n/G); with
        G > 1 compute R-hat/ESS per group. Warns when a group has fewer than 4 units."""
        W = self.ensemble_size
        S, B, D = self.samples.shape
        n = B if W is None else B // W
        if n // self.n_groups < 4:
            import warnings
            warnings.warn(f"only {n // self.n_groups} independent unit(s) per target: "
                          "R-hat across units is unreliable")
        if W is None:
            return self.samples
        return self.samples.reshape(S, n, W, D).mean(2)


@torch.no_grad()
def sweep_kernel(path: GeometricPath, explorer, state: NRPTState, rand: SweepRandomness,
                 pairs: Optional[Sequence[Tensor]] = None,
                 ensemble_size: Optional[int] = None) -> NRPTState:
    """Deterministic sweep given its randomness.

    ``ensemble_size = W``: ensemble explorers treat each block of W consecutive ladders at one
    slot as an ensemble of walkers (docs/design/ENSEMBLE_DESIGN.md section 2).

    With an int parity (DEO) the returned state has ``parity = 1 - rand.parity``
    (the next DEO parity). With a per-ladder parity tensor (randomized-parity
    baseline) the state's parity field is returned unchanged.
    """
    B, K, D = state.shape
    G = state.n_groups
    dg = state.diagnostics
    gidx = group_index(B, G, state.x.device)  # (B,) or None
    betas_l, step_l, pre_l = ladder_params(state)  # (B,K), (B,K), (B,K,D)
    # 1. exact reference refresh at slot 0 (label stays at its slot). An exact
    # draw must have finite log_q; its score may be finite or -inf (target
    # zero). Anything else is a broken density: count it, and poison the
    # cached score with NaN so the exchange rejects (and counts) any swap of
    # it out of slot 0; the next refresh replaces it. The draw itself is never
    # conditioned on, which would bias the refresh.
    lq_r, s_r = path.components(rand.x_ref, gidx)
    bad_ref = ~torch.isfinite(lq_r) | torch.isnan(s_r) | (s_r == float("inf"))
    s_r = torch.where(bad_ref, torch.full_like(s_r, float("nan")), s_r)
    # 2. local exploration at slots 1..K-1, flattened to (B*(K-1), D)
    xs = state.x[:, 1:].reshape(-1, D)
    lq = state.log_q[:, 1:].reshape(-1)
    sc = state.score[:, 1:].reshape(-1)
    beta = betas_l[:, 1:].to(state.x.dtype).reshape(-1)
    step = step_l[:, 1:].reshape(B * (K - 1), *step_l.shape[2:])
    pre = pre_l[:, 1:].reshape(-1, D)
    g_rows = gidx.repeat_interleave(K - 1) if gidx is not None else None
    layout = (B // ensemble_size, ensemble_size, K - 1) if ensemble_size else None
    xs, lq, sc, att, acc, n_bad = run_local(path, explorer, xs, lq, sc, beta, step, pre, rand.local,
                                            g_rows, layout)
    M = att.shape[1]
    c_att = att.view(G, B // G, K - 1, M).sum(1)  # (G,K-1,M)
    c_acc = acc.view(G, B // G, K - 1, M).sum(1)
    x = torch.cat([rand.x_ref[:, None], xs.view(B, K - 1, D)], 1)
    log_q = torch.cat([lq_r[:, None], lq.view(B, K - 1)], 1)
    score = torch.cat([s_r[:, None], sc.view(B, K - 1)], 1)
    # 3. exchange (shared betas when ungrouped, per-ladder betas when grouped)
    fd = dg.edge_accept_prob_sum.dtype
    xbetas = betas_l if state.grouped else state.betas
    if isinstance(rand.parity, Tensor):
        perm, accept, log_alpha, bad_x, active = masked_exchange_kernel(
            xbetas, score, rand.log_u_exchange, rand.parity)
        lo = torch.arange(K - 1, device=x.device, dtype=torch.int64)
        att = active.to(torch.int64)  # (B,K-1)
        next_parity = state.parity
    else:
        lo = pairs[rand.parity] if pairs is not None else pair_lower_indices(K, rand.parity, x.device)
        perm, accept, log_alpha, bad_x = deo_kernel(xbetas, score, rand.log_u_exchange, lo)
        att = torch.ones_like(accept, dtype=torch.int64)  # (B,P)
        active = None
        next_parity = 1 - rand.parity
    alpha = torch.exp(log_alpha.to(fd))
    rej = -torch.expm1(log_alpha.to(fd))
    if active is not None:
        rej = rej * active
    n_att = att.sum(0)
    P = lo.numel()
    g_att = att.view(G, B // G, P).sum(1)
    g_rej = rej.view(G, B // G, P).sum(1)
    x = permute_slots(x, perm)
    log_q = permute_slots(log_q, perm)
    score = permute_slots(score, perm)
    rid = permute_slots(state.replica_id, perm)
    trip_state, round_trips = update_round_trips(dg.trip_state, dg.round_trips, rid)
    zero_local = torch.zeros(1, dtype=torch.int64, device=x.device)
    dg = replace(
        dg,
        n_sweeps=dg.n_sweeps + 1,
        edge_attempts=dg.edge_attempts.index_add(0, lo, n_att),
        edge_accepts=dg.edge_accepts.index_add(0, lo, accept.sum(0)),
        edge_accept_prob_sum=dg.edge_accept_prob_sum.index_add(0, lo, alpha.sum(0)),
        edge_rejection_sum=dg.edge_rejection_sum.index_add(0, lo, rej.sum(0)),
        local_attempts=dg.local_attempts + torch.cat([zero_local, c_att.sum((0, 2))]),
        local_accepts=dg.local_accepts + torch.cat([zero_local, c_acc.sum((0, 2))]),
        nonfinite_local=dg.nonfinite_local + n_bad,
        nonfinite_exchange=dg.nonfinite_exchange + bad_x.sum(),
        nonfinite_reference=dg.nonfinite_reference + bad_ref.sum(),
        trip_state=trip_state,
        round_trips=round_trips,
        group_edge_attempts=dg.group_edge_attempts.index_add(1, lo, g_att),
        group_edge_rejection_sum=dg.group_edge_rejection_sum.index_add(1, lo, g_rej),
        group_local_attempts=dg.group_local_attempts + torch.cat(
            [torch.zeros(G, 1, dtype=torch.int64, device=x.device), c_att.sum(2)], 1),
        group_local_accepts=dg.group_local_accepts + torch.cat(
            [torch.zeros(G, 1, dtype=torch.int64, device=x.device), c_acc.sum(2)], 1),
        component_local_attempts=dg.component_local_attempts + torch.cat(
            [torch.zeros(G, 1, M, dtype=torch.int64, device=x.device), c_att], 1),
        component_local_accepts=dg.component_local_accepts + torch.cat(
            [torch.zeros(G, 1, M, dtype=torch.int64, device=x.device), c_acc], 1),
    )
    return replace(state, x=x, log_q=log_q, score=score, replica_id=rid,
                   parity=next_parity, sweep_index=state.sweep_index + 1, diagnostics=dg)


class NRPT:
    """Nonreversible parallel tempering with B independent ladders of K slots.

    ``n_groups = G > 1`` splits the ladders into G contiguous groups of B/G
    ladders (ladder b in group b // (B/G)). Each group has its own slot
    parameters (betas (G,K), step sizes (G,K), preconditioner (G,K,D)) and,
    with a grouped path, its own target (e.g. one dataset per group); warmup
    adapts each group from its own ladders only. Ladders never interact, except through an
    ensemble explorer: with ``ensemble_size = W`` each block of W consecutive ladders (within one
    group) forms, at every slot, an ensemble of W walkers for the stretch / DE moves. Ladders of
    a block are then dependent; ``SampleResult.independent_units`` gives the ensemble-mean
    traces for R-hat/ESS.
    """

    def __init__(
        self,
        path: GeometricPath,
        explorer,
        n_temperatures: Optional[int] = None,
        betas: Optional[Sequence[float] | Tensor] = None,
        n_ladders: int = 1,
        n_local_steps: int = 1,
        exchange: str = "deo",
        nonfinite: str = "count",
        device="cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        n_groups: int = 1,
        ensemble_size: Optional[int] = None,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = dtype
        if betas is None:
            if n_temperatures is None:
                raise ValueError("pass n_temperatures or betas")
            betas = torch.linspace(0.0, 1.0, n_temperatures, dtype=torch.float64)
        betas = (betas.detach().to(torch.float64) if isinstance(betas, Tensor)
                 else torch.as_tensor(betas, dtype=torch.float64))
        if n_temperatures is not None and betas.numel() != n_temperatures:
            raise ValueError("n_temperatures disagrees with len(betas)")
        if betas.dim() != 1 or betas.numel() < 2:
            raise ValueError("betas must be 1-D with K >= 2")
        for b, what in ((betas, "betas"), (betas.to(dtype), f"betas cast to {dtype}")):
            if b[0] != 0 or b[-1] != 1 or not (b.diff() > 0).all():
                raise ValueError(f"{what} must be strictly increasing from 0 to 1")
        if exchange not in ("deo", "reversible"):
            raise ValueError("exchange must be 'deo' or 'reversible'")
        if nonfinite not in ("count", "raise"):
            raise ValueError("nonfinite must be 'count' or 'raise'")
        if n_ladders < 1 or n_local_steps < 0:
            raise ValueError("need n_ladders >= 1 and n_local_steps >= 0")
        if n_groups < 1 or n_ladders % n_groups:
            raise ValueError("n_groups must divide n_ladders")
        if (n_groups > 1) != bool(getattr(path, "grouped", False)) and n_groups > 1:
            raise ValueError("n_groups > 1 needs a grouped path (GeometricPath(..., grouped=True))")
        if getattr(path, "grouped", False) and n_groups == 1:
            raise ValueError("a grouped path needs n_groups > 1")
        self.W = check_ensemble_size(explorer, ensemble_size, n_ladders, n_groups)
        self.path = path
        self.explorer = explorer
        self.M = n_components(explorer)
        self.G = n_groups
        self.K = betas.numel()
        b = betas.to(device=self.device, dtype=dtype)
        self.betas = b if n_groups == 1 else b.expand(n_groups, self.K).clone()
        self.B = n_ladders
        self.L = n_local_steps
        self.exchange = exchange
        self.nonfinite = nonfinite
        self.seed = seed
        self.rng = RNGStreams(seed, self.device)
        self.pairs = (pair_lower_indices(self.K, 0, self.device),
                      pair_lower_indices(self.K, 1, self.device))

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def initialize(self, x0: Optional[Tensor] = None, max_retries: int = 100) -> NRPTState:
        """Initial state from exact reference draws (default) or explicit x0 (B,K,D).

        Reference-drawn slots whose tempered density is not finite are redrawn,
        at most ``max_retries`` times; explicit x0 must already be valid.
        """
        B, K, G = self.B, self.K, self.G
        g = self.rng["init"]
        gidx = group_index(B, G, self.device)
        if x0 is None:
            x = self.path.sample_reference(B * K, generator=g, device=self.device, dtype=self.dtype)
            D = x.shape[1]
            x = x.view(B, K, D)
        else:
            x = (x0.detach().to(device=self.device, dtype=self.dtype) if isinstance(x0, Tensor)
                 else torch.as_tensor(x0, device=self.device, dtype=self.dtype))
            if x.dim() != 3 or x.shape[:2] != (B, K):
                raise ShapeError(f"x0 must have shape ({B}, {K}, D), got {tuple(x.shape)}")
            D = x.shape[2]
        if self.W is not None and self.W < 2 * D:
            raise ValueError(f"ensemble_size {self.W} < 2 * D = {2 * D}: each half must span the space")
        rows_g = gidx.repeat_interleave(K) if gidx is not None else None
        lq, sc = self.path.components(x.reshape(-1, D), rows_g)
        lq, sc = lq.view(B, K), sc.view(B, K)
        betas_l = self.betas if G == 1 else self.betas.repeat_interleave(B // G, 0)
        for attempt in range(max_retries + 1):
            ell = GeometricPath.tempered(lq, sc, betas_l)
            bad = ~torch.isfinite(ell)
            if not bad.any():
                break
            if x0 is not None or attempt == max_retries:
                raise ValueError(
                    f"initialization has {int(bad.sum())} slot(s) with nonfinite tempered "
                    f"density (slots {sorted(set(bad.nonzero()[:, 1].tolist()))})")
            n_bad = int(bad.sum())
            xn = self.path.sample_reference(n_bad, generator=g, device=self.device, dtype=self.dtype)
            gn = gidx[bad.nonzero()[:, 0]] if gidx is not None else None
            lqn, scn = self.path.components(xn, gn)
            x = x.clone(); lq = lq.clone(); sc = sc.clone()
            x[bad], lq[bad], sc[bad] = xn, lqn, scn
        rid = torch.arange(K, device=self.device).expand(B, K).clone()
        step = self.explorer.initial_step_size(K, self.device, self.dtype).detach()
        pre = torch.ones(K, D, device=self.device, dtype=self.dtype)
        if G > 1:
            step = step.expand(G, *step.shape).clone()
            pre = pre.expand(G, K, D).clone()
        return NRPTState(
            x=x, log_q=lq, score=sc, replica_id=rid, betas=self.betas, step_size=step,
            precond_diag=pre, parity=0, sweep_index=0,
            diagnostics=Diagnostics.zeros(B, K, self.device, G, self.M))

    # ----------------------------------------------------------------- sweeps
    @torch.no_grad()
    def draw_randomness(self, state: NRPTState) -> SweepRandomness:
        B, K, D = state.shape
        x_ref = self.path.sample_reference(B, generator=self.rng["reference"],
                                           device=self.device, dtype=self.dtype)
        if x_ref.shape[1] != D:
            raise ShapeError("sample_reference dimension changed")
        kw = (dict(layout=(B // self.W, self.W, K - 1))
              if getattr(self.explorer, "ensemble", False) else {})
        local = tuple(self.explorer.draw(B * (K - 1), D, self.rng["local"], self.device, self.dtype, **kw)
                      for _ in range(self.L))
        gx = self.rng["exchange"]
        if self.exchange == "deo":
            parity = state.parity
            P = self.pairs[parity].numel()
        else:  # independent fair coin per ladder and sweep
            parity = torch.randint(2, (B,), generator=gx, device=self.device)
            P = K - 1
        log_u = torch.log(torch.rand(B, P, generator=gx, device=self.device, dtype=self.dtype))
        return SweepRandomness(parity=parity, x_ref=x_ref, local=local, log_u_exchange=log_u)

    @torch.no_grad()
    def sweep(self, state: NRPTState) -> NRPTState:
        rand = self.draw_randomness(state)
        return sweep_kernel(self.path, self.explorer, state, rand, self.pairs, self.W)

    def _check_nonfinite(self, state: NRPTState) -> None:
        if self.nonfinite == "raise":
            d = state.diagnostics
            n_l, n_x, n_r = (int(d.nonfinite_local), int(d.nonfinite_exchange),
                             int(d.nonfinite_reference))
            if n_l or n_x or n_r:
                raise NonFiniteError(f"nonfinite densities: {n_l} local proposals, {n_x} exchange "
                                     f"ratios, {n_r} reference draws (by sweep {state.sweep_index})")

    def warmup(self, state: NRPTState, n_sweeps: int, adapt_schedule: bool = False,
               adapt_local: bool = False, adaptation=None):
        """Run sweeps and discard draws; returns (state with reset diagnostics, info).

        ``adapt_schedule`` re-places the ladder by equal estimated barrier;
        ``adapt_local`` tunes step sizes and the diagonal preconditioner. Pass an
        ``AdaptationConfig`` as ``adaptation`` for full control (overrides the
        flags). All adapted parameters are frozen when warmup returns.

        ``info``: with adaptation, a dict with ``rounds`` (one record per adaptation
        round: betas, edge rejections, barrier, round-trip rate, ...), ``final_round``
        and ``cumulative`` (the summary of all warmup sweeps); without adaptation, the
        plain diagnostics summary of the warmup sweeps (``Diagnostics.summary``).
        """
        from .adaptation import AdaptationConfig, adaptive_warmup
        if adaptation is None and (adapt_schedule or adapt_local):
            adaptation = AdaptationConfig(adapt_schedule=adapt_schedule,
                                          adapt_step_size=adapt_local, adapt_precond=adapt_local)
        if adaptation is not None:
            return adaptive_warmup(self, state, n_sweeps, adaptation)
        before = state.diagnostics
        for _ in range(n_sweeps):
            state = self.sweep(state)
        self._check_nonfinite(state)
        info = _diff_diagnostics(state.diagnostics, before).summary(self.exchange)
        B, K, _ = state.shape
        return replace(state, diagnostics=Diagnostics.zeros(B, K, self.device, self.G, self.M)), info

    def sample(self, state: NRPTState, n_sweeps: int, thin: int = 1,
               store_device=None) -> SampleResult:
        """Run n_sweeps sweeps, keeping the cold slot after every sweep whose
        global ``sweep_index`` is a multiple of ``thin`` (so retained draws do
        not depend on how a run is split into calls or resumed).

        Diagnostics in the result cover this call only; the returned state
        keeps accumulating (reset with ``reset_diagnostics``).

        ``result.evidence`` holds the log-evidence estimates of this call's sweeps (stepping
        stone forward/reverse, thermodynamic integration plain/corrected; see
        ``nrptorch.evidence``), using every sweep regardless of ``thin``;
        ``result.evidence_stats`` the underlying statistics, mergeable across calls.
        """
        if thin < 1:
            raise ValueError("thin must be >= 1")
        B, K, D = state.shape
        i0 = state.sweep_index
        S = (i0 + n_sweeps) // thin - i0 // thin
        out = torch.empty(S, B, D, dtype=self.dtype, device=store_device or self.device)
        before = state.diagnostics
        ev = EvidenceAccumulator.from_state(state)
        s = 0
        for _ in range(n_sweeps):
            state = self.sweep(state)
            ev.update(state.score)
            if state.sweep_index % thin == 0:
                out[s].copy_(state.x[:, -1])
                s += 1
        self._check_nonfinite(state)
        diag = _diff_diagnostics(state.diagnostics, before).summary(self.exchange)
        return SampleResult(samples=out, state=state, diagnostics=diag,
                            ensemble_size=self.W, n_groups=self.G,
                            evidence=ev.result(self.G, self.W) if n_sweeps > 0 else None,
                            evidence_stats=ev)

    def reset_diagnostics(self, state: NRPTState) -> NRPTState:
        B, K, _ = state.shape
        return replace(state, diagnostics=Diagnostics.zeros(B, K, self.device, self.G, self.M))

    # ------------------------------------------------------------ checkpoint
    def config(self) -> dict:
        return dict(K=self.K, B=self.B, G=self.G, L=self.L, W=self.W, exchange=self.exchange, seed=self.seed,
                    dtype=str(self.dtype), explorer=getattr(self.explorer, "name", None),
                    explorer_config=(self.explorer.config() if hasattr(self.explorer, "config") else None),
                    tuning=tuning_signature(self.explorer), betas=self.betas.cpu())

    def checkpoint(self, state: NRPTState) -> dict:
        return dict(version=6, config=self.config(), state=state.to_dict(),
                    rng=self.rng.get_state())

    def restore(self, ckpt: dict) -> NRPTState:
        """Restore a version-6 checkpoint, or a version-5 one (single explorer, no ensembles;
        its per-component counters are rebuilt from the per-group ones)."""
        version = ckpt.get("version")
        if version not in (5, 6):
            raise ValueError(f"unsupported checkpoint version {version!r}")
        cfg, mine = dict(ckpt["config"]), self.config()
        sd = ckpt["state"]
        if version == 5:
            cfg["W"] = None
            cfg["tuning"] = historical_tuning(self.explorer)
            dg = dict(sd["diagnostics"])
            dg["component_local_attempts"] = dg["group_local_attempts"][..., None].clone()
            dg["component_local_accepts"] = dg["group_local_accepts"][..., None].clone()
            sd = dict(sd, diagnostics=dg)
        for k in ("K", "B", "G", "L", "W", "exchange", "dtype", "explorer", "explorer_config", "tuning"):
            if cfg[k] != mine[k]:
                raise ValueError(f"checkpoint {k}={cfg[k]!r} incompatible with sampler {mine[k]!r}")
        self.rng.set_state(ckpt["rng"])
        state = NRPTState.from_dict(sd, device=self.device)
        self.betas = state.betas
        return state


def _diff_diagnostics(after: Diagnostics, before: Diagnostics) -> Diagnostics:
    """Counters accumulated between two diagnostics snapshots of one run."""
    return Diagnostics(
        n_sweeps=after.n_sweeps - before.n_sweeps,
        edge_attempts=after.edge_attempts - before.edge_attempts,
        edge_accepts=after.edge_accepts - before.edge_accepts,
        edge_accept_prob_sum=after.edge_accept_prob_sum - before.edge_accept_prob_sum,
        edge_rejection_sum=after.edge_rejection_sum - before.edge_rejection_sum,
        local_attempts=after.local_attempts - before.local_attempts,
        local_accepts=after.local_accepts - before.local_accepts,
        nonfinite_local=after.nonfinite_local - before.nonfinite_local,
        nonfinite_exchange=after.nonfinite_exchange - before.nonfinite_exchange,
        nonfinite_reference=after.nonfinite_reference - before.nonfinite_reference,
        trip_state=after.trip_state,
        round_trips=after.round_trips - before.round_trips,
        group_edge_attempts=after.group_edge_attempts - before.group_edge_attempts,
        group_edge_rejection_sum=after.group_edge_rejection_sum - before.group_edge_rejection_sum,
        group_local_attempts=after.group_local_attempts - before.group_local_attempts,
        group_local_accepts=after.group_local_accepts - before.group_local_accepts,
        component_local_attempts=after.component_local_attempts - before.component_local_attempts,
        component_local_accepts=after.component_local_accepts - before.component_local_accepts,
    )


def check_ensemble_size(explorer, ensemble_size, n_rows: int, n_groups: int) -> Optional[int]:
    """Validate ``ensemble_size`` against the explorer and the row/group layout."""
    if getattr(explorer, "ensemble", False):
        if ensemble_size is None:
            raise ValueError(f"{getattr(explorer, 'name', 'this explorer')} is an ensemble explorer: "
                             "pass ensemble_size")
        W = int(ensemble_size)
        if W < 2 or W % 2:
            raise ValueError(f"ensemble_size must be even and >= 2, got {ensemble_size}")
        if (n_rows // n_groups) % W:
            raise ValueError(f"ensemble_size {W} must divide the {n_rows // n_groups} ladders/chains "
                             "per group (an ensemble never spans two groups)")
        return W
    if ensemble_size is not None:
        raise ValueError("ensemble_size is only used with ensemble explorers (StretchMove, DEMove)")
    return None
