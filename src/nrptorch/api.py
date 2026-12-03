"""One-call interface: ``nrptorch.sample(log_likelihood, prior)``.

A thin wrapper around :class:`NRPT`: it builds the geometric path and the explorer, runs
``initialize`` -> adaptive ``warmup`` -> ``sample`` and returns the draws with a diagnostic
report. Nothing here changes the algorithm; for full control use the classes directly.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

import torch
from torch import Tensor

from . import diagnostics as dg
from .adaptation import AdaptationConfig
from .paths import GeometricPath
from .sampler import NRPT

# thresholds of the warnings in Result.warnings (documented in docs/guide/sample.md)
RHAT_MAX = 1.01
ESS_MIN = 100.0
EDGE_REJECTION_MAX = 0.9


# ---------------------------------------------------------------------------- priors
def _real_support(constraint) -> bool:
    from torch.distributions import constraints
    c = constraint
    while isinstance(c, constraints.independent):
        c = c.base_constraint
    return c is constraints.real or isinstance(c, type(constraints.real))


class TorchDistributionReference:
    """Adapts a ``torch.distributions.Distribution`` over R^D to the reference contract of
    :class:`GeometricPath`: ``log_prob`` (N, D) -> (N,) and exact draws from a supplied
    ``torch.Generator``.

    torch distributions sample from the global RNG, so a seed is drawn from the generator and
    the draw runs with the global RNG forked (CPU and every initialized CUDA device): draws are
    reproducible from the generator and no global RNG state changes. The distribution's
    ``batch_shape + event_shape`` must be ``(D,)`` and its support all of R^D (reparametrize
    bounded parameters, e.g. sample a log-scale)."""

    def __init__(self, dist: torch.distributions.Distribution):
        shape = tuple(dist.batch_shape) + tuple(dist.event_shape)
        if len(shape) != 1:
            raise ValueError(f"prior must have batch_shape + event_shape == (D,), got {shape}; "
                             f"use .to_event() / .expand() to make it a distribution over R^D")
        if not _real_support(dist.support):
            raise ValueError(f"prior support must be all of R^D (got {dist.support}); "
                             f"reparametrize bounded parameters (e.g. sample a log-scale)")
        self.dist = dist
        self.D = shape[0]

    def log_prob(self, x: Tensor) -> Tensor:
        dev = self._device()
        lp = self.dist.log_prob(x.to(dev))
        return lp.reshape(x.shape[0], -1).sum(1).to(device=x.device, dtype=x.dtype)

    def sample(self, n: int, *, generator: torch.Generator, device, dtype) -> Tensor:
        seed = int(torch.randint(0, 2 ** 62, (1,), generator=generator, device=generator.device))
        devs = (list(range(torch.cuda.device_count()))
                if torch.cuda.is_available() and torch.cuda.is_initialized() else [])
        with torch.random.fork_rng(devices=devs):
            torch.default_generator.manual_seed(seed)
            for d in devs:
                with torch.cuda.device(d):
                    torch.cuda.manual_seed(seed)
            x = self.dist.sample((n,))
        return x.reshape(n, self.D).to(device=device, dtype=dtype)

    def _device(self):
        for v in vars(self.dist).values():
            if isinstance(v, Tensor):
                return v.device
        return torch.device("cpu")


def _as_reference(prior):
    if isinstance(prior, torch.distributions.Distribution):
        return TorchDistributionReference(prior)
    if callable(getattr(prior, "log_prob", None)) and callable(getattr(prior, "sample", None)):
        return prior
    raise TypeError("prior / reference must be a torch Distribution or an object with log_prob(x) "
                    "and sample(n, *, generator, device, dtype), e.g. nrptorch.DiagNormalReference")


def _dimension(ref, device, dtype) -> int:
    if hasattr(ref, "D"):
        return int(ref.D)
    g = torch.Generator(device=torch.device(device)).manual_seed(0)
    return int(ref.sample(1, generator=g, device=device, dtype=dtype).shape[1])


# ---------------------------------------------------------------------------- explorers
ENSEMBLE_EXPLORERS = ("stretch", "de")


def make_explorer(name: str, D: int, n_leapfrog: int = 8):
    """Explorer by name with its default initial step size (adaptation tunes it)."""
    from .ensemble import DEMove, StretchMove
    from .explorers import HMC, MALA, RandomWalkMH
    if name == "rwm":
        return RandomWalkMH(RandomWalkMH.default_step(D))
    if name == "mala":
        return MALA(MALA.default_step(D))
    if name == "hmc":
        h = HMC(1.0, n_leapfrog=n_leapfrog)
        h.step_size = h.default_step(D)
        return h
    if name == "stretch":
        return StretchMove()
    if name == "de":
        return DEMove()
    raise ValueError(f"explorer must be one of 'rwm', 'mala', 'hmc', 'stretch', 'de' or an explorer "
                     f"object, got {name!r}")


# ---------------------------------------------------------------------------- result
@dataclass
class Result:
    """Output of :func:`sample`.

    ``samples``: (S, n_ladders, D) cold-temperature draws. ``diagnostics``: the sampler's summary
    of the production sweeps (round trips, swap rejections, barrier, log-evidence, ...).
    ``warnings``: plain-language flags raised by :func:`sample` (empty when none apply).
    ``sampler`` and ``state`` continue the run (``sampler.sample(state, ...)``) or checkpoint it.
    """
    samples: Tensor
    diagnostics: dict
    warnings: list
    sampler: NRPT
    state: Any
    warmup_info: dict = field(default_factory=dict)
    coordinate_summary: dict = field(default_factory=dict)
    units: Optional[Tensor] = None

    @property
    def log_evidence(self) -> float:
        """Forward stepping-stone estimate of log Z (log marginal likelihood when the reference is
        the prior). See ``log_evidence_backward`` / ``log_evidence_se`` in ``diagnostics``."""
        return self.diagnostics["log_evidence"]

    def summary(self) -> dict:
        """Run-level and per-coordinate summary (mean, sd, ess_bulk, ess_tail, rhat)."""
        d = self.diagnostics
        flat = self.samples.reshape(-1, self.samples.shape[-1]).double()
        coords = {}
        for j, (name, st) in enumerate(self.coordinate_summary.items()):
            coords[name] = dict(mean=float(flat[:, j].mean()), sd=float(flat[:, j].std()), **st)
        return dict(
            round_trip_rate=d.get("round_trip_rate"),
            barrier_estimate=d.get("barrier_estimate"),
            max_edge_rejection=float(torch.nan_to_num(d["edge_rejection"], nan=0.0).max())
            if "edge_rejection" in d else None,
            log_evidence=d.get("log_evidence"),
            log_evidence_backward=d.get("log_evidence_backward"),
            log_evidence_se=d.get("log_evidence_se"),
            coordinates=coords,
            warnings=list(self.warnings),
        )

    def __str__(self) -> str:
        s = self.summary()
        lines = [f"nrptorch.sample: {self.samples.shape[0]} draws x {self.samples.shape[1]} ladders, "
                 f"D = {self.samples.shape[2]}",
                 f"  round trips / sweep / ladder: {s['round_trip_rate']:.4g}   "
                 f"barrier estimate: {s['barrier_estimate']:.3g}   "
                 f"max swap rejection: {s['max_edge_rejection']:.3g}",
                 f"  log evidence: {s['log_evidence']:.4f} (backward {s['log_evidence_backward']:.4f}, "
                 f"se {s['log_evidence_se']:.2g})",
                 "  coordinate        mean        sd   ess_bulk   rhat"]
        for name, c in s["coordinates"].items():
            lines.append(f"  {name:<12} {c['mean']:>10.4g} {c['sd']:>9.4g} {c['ess_bulk']:>10.1f} "
                         f"{c['rhat']:>6.3f}")
        lines += [f"  WARNING: {w}" for w in s["warnings"]] or ["  no warnings"]
        return "\n".join(lines)

    def to_arviz(self, names: Optional[Sequence[str]] = None):
        """ArviZ InferenceData with one chain per ladder (requires ``arviz``). With an ensemble
        explorer, chains of one ensemble are not independent: compute R-hat from ``units``."""
        import inspect

        import arviz as az
        x = self.samples.detach().double().cpu().numpy().swapaxes(0, 1)  # (chain, draw, D)
        if names is None:
            post = {"x": x}
        else:
            if len(names) != x.shape[-1]:
                raise ValueError("names must have one entry per coordinate")
            post = {n: x[..., j] for j, n in enumerate(names)}
        if "posterior" in inspect.signature(az.from_dict).parameters:  # ArviZ < 1.0
            return az.from_dict(posterior=post)
        return az.from_dict({"posterior": post})  # ArviZ >= 1.0 (DataTree)


def _warnings(diag: dict, coords: dict, n_units: int) -> list:
    out = []
    if n_units >= 2 and coords:
        rh = max(c["rhat"] for c in coords.values())
        if not math.isfinite(rh) or rh > RHAT_MAX:
            out.append(f"R-hat up to {rh:.3g} (> {RHAT_MAX}): independent ladders disagree; run longer "
                       f"or check for modes the ladders have not all visited")
        ess = min(c["ess_bulk"] for c in coords.values())
        if not math.isfinite(ess) or ess < ESS_MIN:
            out.append(f"bulk ESS as low as {ess:.0f} (< {ESS_MIN:.0f}): too few effective draws for "
                       f"stable estimates")
    elif n_units < 2:
        out.append("fewer than 2 independent units: R-hat and the evidence standard error are "
                   "unavailable")
    if diag.get("round_trip_rate", 1.0) == 0.0:
        out.append("no replica completed a round trip between the reference and the target: the "
                   "ladder did not communicate; add temperatures, local steps or sweeps")
    nf = sum(int(diag.get(k, 0)) for k in ("nonfinite_local", "nonfinite_exchange", "nonfinite_reference"))
    if nf:
        out.append(f"{nf} non-finite densities (NaN or +inf) were encountered and rejected; check the "
                   f"model for numerical problems")
    if "edge_rejection" in diag:
        r = torch.nan_to_num(diag["edge_rejection"], nan=1.0)
        if float(r.max()) > EDGE_REJECTION_MAX:
            out.append(f"swap rejection reaches {float(r.max()):.2f} on some pair of neighbouring "
                       f"temperatures (> {EDGE_REJECTION_MAX}): add temperatures")
    lf, lb, se = (diag.get(k) for k in ("log_evidence", "log_evidence_backward", "log_evidence_se"))
    if lf is not None and lb is not None:
        if not (math.isfinite(lf) and math.isfinite(lb)):
            out.append("the log-evidence estimate is not finite")
        else:
            tol = max(1.0, 3.0 * se) if se is not None and math.isfinite(se) else 1.0
            if abs(lf - lb) > tol:
                out.append(f"forward and backward log-evidence estimates differ by {abs(lf - lb):.3g} "
                           f"(> {tol:.3g}): add temperatures or sweeps before trusting log Z")
    return out


# ---------------------------------------------------------------------------- sample
def sample(log_likelihood: Optional[Callable[[Tensor], Tensor]] = None,
           prior=None,
           *,
           log_target: Optional[Callable[[Tensor], Tensor]] = None,
           reference=None,
           n_samples: int = 4096,
           warmup: int = 2048,
           n_temperatures: int = 32,
           n_ladders: Optional[int] = None,
           explorer: Union[str, Any] = "rwm",
           n_local_steps: int = 1,
           ensemble_size: Optional[int] = None,
           n_leapfrog: int = 8,
           thin: int = 1,
           adaptation: Optional[AdaptationConfig] = None,
           device="cpu",
           dtype: torch.dtype = torch.float32,
           seed: int = 0,
           names: Optional[Sequence[str]] = None,
           warn: bool = True) -> Result:
    """Sample a posterior (or any unnormalized density) with nonreversible parallel tempering.

    Bayesian use: ``sample(log_likelihood, prior)``; the path runs from the prior to the
    posterior and ``Result.log_evidence`` estimates the log marginal likelihood. General use:
    ``sample(log_target=f, reference=q)`` with a normalized, exactly sampleable reference q.

    ``prior`` / ``reference``: a ``torch.distributions.Distribution`` over R^D (shape (D,)), or
    an object with ``log_prob(x)`` and ``sample(n, *, generator, device, dtype)`` such as
    :class:`nrptorch.DiagNormalReference`. ``log_likelihood`` / ``log_target``: (N, D) -> (N,).

    ``explorer``: 'rwm', 'mala', 'hmc', 'stretch', 'de', or an explorer object. The ensemble
    explorers ('stretch', 'de') couple ``ensemble_size`` ladders per ensemble (default 2D,
    which must be even); ``n_ladders`` then defaults to 4 ensembles.

    Warmup adapts the ladder, step sizes and preconditioner (``adaptation`` overrides the
    defaults); ``n_samples`` production sweeps follow, keeping every ``thin``-th cold draw.
    Diagnostics that indicate an untrustworthy run are collected in ``Result.warnings`` and,
    with ``warn=True``, also issued as Python warnings.
    """
    if (log_likelihood is None) == (log_target is None):
        raise ValueError("pass exactly one of log_likelihood (with prior) or log_target (with reference)")
    if log_likelihood is not None:
        if prior is None or reference is not None:
            raise ValueError("log_likelihood needs prior= (and no reference=)")
        ref = _as_reference(prior)
    else:
        if reference is None or prior is not None:
            raise ValueError("log_target needs reference= (and no prior=)")
        ref = _as_reference(reference)
    D = _dimension(ref, device, dtype)
    path = GeometricPath(ref.log_prob, ref.sample, log_likelihood=log_likelihood, log_target=log_target)

    is_ensemble = (explorer in ENSEMBLE_EXPLORERS) if isinstance(explorer, str) \
        else getattr(explorer, "name", None) in ENSEMBLE_EXPLORERS
    ex = make_explorer(explorer, D, n_leapfrog) if isinstance(explorer, str) else explorer
    if is_ensemble:
        W = ensemble_size or 2 * D
        B = n_ladders or 4 * W
    else:
        if ensemble_size is not None:
            raise ValueError("ensemble_size applies only to the ensemble explorers 'stretch' and 'de'")
        W, B = None, (n_ladders or 8)

    sampler = NRPT(path, ex, n_temperatures=n_temperatures, n_ladders=B, n_local_steps=n_local_steps,
                   device=device, dtype=dtype, seed=seed, ensemble_size=W)
    state = sampler.initialize()
    state, winfo = sampler.warmup(state, warmup, adaptation=adaptation or AdaptationConfig())
    res = sampler.sample(state, n_samples, thin=thin)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the < 4 units warning is reported in Result.warnings
        units = res.independent_units()
    names = list(names) if names is not None else [f"x[{j}]" for j in range(D)]
    if len(names) != D:
        raise ValueError(f"names has {len(names)} entries, the dimension is {D}")
    n_units, S = units.shape[1], units.shape[0]
    coords = {}
    if n_units >= 2 and S >= 4:
        per = dg.summarize(units, names)
        coords = {n: dict(ess_bulk=per[n]["ess_bulk"], ess_tail=per[n]["ess_tail"], rhat=per[n]["rhat"])
                  for n in names}
    flags = _warnings(res.diagnostics, coords, n_units)
    if warn:
        for f in flags:
            warnings.warn(f, RuntimeWarning, stacklevel=2)
    return Result(samples=res.samples, diagnostics=res.diagnostics, warnings=flags, sampler=sampler,
                  state=res.state, warmup_info=winfo, coordinate_summary=coords, units=units)
