"""Pyro integration: sample the posterior of a Pyro model with NRPT.

Design: docs/PYRO_DESIGN.md. The tempering path runs from the model's prior to its
posterior in unconstrained coordinates u (Pyro's ``biject_to`` transforms, as NUTS uses):

    pi_beta(u) ∝ prior_U(u) * L(u)^beta,
    log prior_U(u) = sum_s [log p(z_s | parents) + log|det dT_s/du_s|],  z_s = T_s(u_s),
    log L(u) = sum over observed sites of log p(y | z).

Each transform T_s is built from the site's support *during* the model run (a messenger), so
supports that depend on other latents (``z ~ Uniform(0, a)``) are mapped correctly. The prior
is the exact reference (drawn by running the model forward). States are batched by wrapping the
model in an outer particle plate at dim -(max_plate_nesting + 1), the mechanism of
``Trace_ELBO(vectorize_particles=True)``; at construction the batched densities are checked
against a per-state loop.

Pyro's distribution validation is on, as for NUTS. A state for which it raises (an invalid
parameter, or an observation outside the support, i.e. zero likelihood) is scored with
log-likelihood -inf; such states are counted (``n_invalid_states``) and reported in the run
diagnostics. Batches containing them are bisected, so valid states keep batched speed.

Known limitations (shared with Pyro's NUTS, which uses the same transforms): a latent whose
distribution declares a wider support than it has (e.g. some TransformedDistributions) is
explored on the declared support; boundary-heavy priors (e.g. LKJ with small concentration, or
very narrow float32 intervals) can give a few exact prior draws a nonfinite density, which the
sampler counts as nonfinite reference draws (``nonfinite_reference`` in the diagnostics).

Version 1 scope: continuous latent sites with unscaled, unmasked priors (no ``poutine.scale`` /
``mask`` on latents, no ``obs_mask`` imputation); no subsampling plates; static model
structure. Everything else raises ``PyroModelError``. The model, its data and any
``pyro.param`` values must not change while a sampler uses it (densities are cached per batch).

Requires ``pip install nrptorch[pyro]`` (pyro-ppl >= 1.9).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from torch import Tensor

try:
    import pyro
    import pyro.poutine as poutine
    from pyro.poutine.messenger import Messenger
    from pyro.poutine.util import site_is_subsample
    from torch.distributions import biject_to
except ImportError as e:  # pragma: no cover
    raise ImportError("nrptorch.pyro needs pyro-ppl: pip install 'nrptorch[pyro]'") from e

from .adaptation import AdaptationConfig
from .diagnostics import summarize
from .paths import GeometricPath
from .sampler import NRPT

PARTICLE_PLATE = "_nrpt_particles"


class PyroModelError(ValueError):
    pass


@dataclass
class _Site:
    name: str
    shape: tuple  # constrained value shape (single state)
    batch_shape: tuple
    ushape: tuple  # unconstrained shape (single state)
    offset: int
    size: int


def _is_latent(site) -> bool:
    return (site["type"] == "sample" and not site_is_subsample(site) and not site["is_observed"]
            and not site["infer"].get("_deterministic", False))


def _is_scored_observation(site) -> bool:
    return (site["type"] == "sample" and not site_is_subsample(site) and site["is_observed"]
            and not site["infer"].get("_deterministic", False))


_UNNORMALIZED = ("MaskedDistribution", "ImproperUniform", "Unit", "Delta")


def _improper_prior(fn, seen: Optional[set] = None) -> Optional[str]:
    """Name of a node that makes the site's prior unnormalized or not exactly sampleable
    (masked, improper, Delta with log_density), searching the whole distribution tree:
    wrappers (base_dist) and composites (mixture components, any Distribution attribute).
    Every node is visited once (identity set), at any depth."""
    seen = set() if seen is None else seen
    if id(fn) in seen:
        return None
    seen.add(id(fn))
    if type(fn).__name__ in _UNNORMALIZED:
        return type(fn).__name__
    for v in vars(fn).values():
        kids = v if isinstance(v, (list, tuple)) else (v,)
        for k in kids:
            if isinstance(k, torch.distributions.Distribution):
                bad = _improper_prior(k, seen)
                if bad:
                    return bad
    return None


def _constraint_has_tensors(c, seen=None) -> bool:
    seen = set() if seen is None else seen
    if id(c) in seen:
        return False
    seen.add(id(c))
    for v in vars(c).values():
        if isinstance(v, Tensor):
            return True
        if isinstance(v, torch.distributions.constraints.Constraint) and _constraint_has_tensors(v, seen):
            return True
    return False


def _is_validation_error(e: BaseException) -> bool:
    """A distribution-validation failure (invalid parameter, value outside the support).
    Recognized by torch's validation messages ("Expected parameter ...", "Expected value
    argument ...", possibly after Pyro's "Error while computing log_prob at site ..." prefix), or
    by a ValueError raised inside torch/pyro distribution code whose message is not about shapes
    (shape errors are model bugs and must propagate). The cause chain is followed."""
    import traceback
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, ValueError):
            lines = [ln.strip().lower() for ln in str(e).splitlines()]
            if any(ln.startswith(("expected parameter", "expected value argument")) for ln in lines):
                return True
            frames = traceback.extract_tb(e.__traceback__)
            origin = frames[-1].filename.replace("\\", "/") if frames else ""
            if ("/torch/distributions/" in origin or "/pyro/distributions/" in origin) and not any(
                    w in str(e).lower() for w in ("shape", "size", "dimension", "broadcast")):
                return True
        e = e.__cause__ or e.__context__
    return False


def _elementwise_valid(d, value):
    """Validity of ``value`` under distribution ``d`` per batch element of ``d`` (bool tensor or
    Python bool), applying every mask at its own dimensions before any event reduction:
    Independent reduces its reinterpreted dims only after its base's masks are applied;
    MaskedDistribution exempts masked entries; ExpandedDistribution broadcasts its base; any
    other distribution checks its support (which reduces its own event dims)."""
    name = type(d).__name__
    base = d.__dict__.get("base_dist")
    if name == "Independent" and base is not None:
        inner = _elementwise_valid(base, value)
        n = d.reinterpreted_batch_ndims
        if isinstance(inner, bool) or n == 0:
            return inner
        inner = torch.as_tensor(inner)
        shape = tuple(base.batch_shape)
        inner = inner.expand(torch.broadcast_shapes(inner.shape, shape)) if inner.dim() else inner
        return inner.flatten(-n).all(-1) if inner.dim() >= n else bool(inner.all())
    if name == "MaskedDistribution" and base is not None:
        m = d.__dict__.get("_mask")
        if m is False:
            return True
        inner = _elementwise_valid(base, value)
        if m is True or m is None:
            return inner
        return torch.as_tensor(inner) | ~m
    if name == "ExpandedDistribution" and base is not None:
        return _elementwise_valid(base, value)
    return d.support.check(value)


def _observed_site_valid(site) -> bool:
    """One state, one observed site: parameters valid and every unmasked observation inside the
    support. Site masks (poutine.mask) and distribution masks (MaskedDistribution, at their own
    dimensions, before Independent event reductions) exempt entries."""
    m = site["mask"]
    if m is False:
        return True
    if not _all_params_valid(site["fn"]):
        return False
    ok = _elementwise_valid(site["fn"], site["value"])
    if isinstance(ok, bool):
        return ok
    if isinstance(m, Tensor):
        try:
            ok = ok | ~m
        except RuntimeError:  # shapes do not align: the site mask cannot exempt anything
            pass
    return bool(torch.as_tensor(ok).all())


def _all_params_valid(fn) -> bool:
    """Every explicitly set parameter of every distribution in the tree satisfies its constraint
    (one state: the result is reduced to a single bool, so no shape alignment is involved)."""
    from torch.distributions import constraints
    seen, stack = set(), [fn]
    while stack:
        d = stack.pop()
        if id(d) in seen:
            continue
        seen.add(id(d))
        for pname, c in getattr(d, "arg_constraints", {}).items():
            par = d.__dict__.get(pname)
            if isinstance(par, Tensor) and not constraints.is_dependent(c) and not bool(c.check(par).all()):
                return False
        for v in vars(d).values():
            stack += [k for k in (v if isinstance(v, (list, tuple)) else (v,))
                      if isinstance(k, torch.distributions.Distribution)]
    return True


def _unwrap_mixture(c, name: str = ""):
    """Constraint with same-family-mixture wrappers removed, recursing through independent
    (to_event) wrappers and keeping their event dims. A mixture's support is its components'
    support, which is only well defined here when it has no tensor parameters (real, positive,
    simplex, ...): component-shaped bounds (e.g. a mixture of Uniforms) are rejected."""
    from torch.distributions import constraints
    if "MixtureSameFamily" in type(c).__name__ and hasattr(c, "base_constraint"):
        base = _unwrap_mixture(c.base_constraint, name)
        if _constraint_has_tensors(base):
            raise PyroModelError(
                f"latent site {name!r}: a mixture prior whose components have parameter-dependent "
                f"supports ({type(base).__name__}) is not supported")
        return base
    if type(c).__name__ == "_IndependentConstraint":
        return constraints.independent(_unwrap_mixture(c.base_constraint, name),
                                       c.reinterpreted_batch_ndims)
    return c


def _support_transform(fn, name: str = ""):
    """biject_to(support) after unwrapping same-family-mixture constraints."""
    return biject_to(_unwrap_mixture(fn.support, name))


def _all_rng_devices():
    """CUDA devices whose RNG state torch.manual_seed touches (all of them, if initialized)."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return list(range(torch.cuda.device_count()))
    return []


def _seeded(seed: int):
    """Context: CPU RNG and every initialized CUDA device's RNG seeded with ``seed``; all of
    them restored on exit. Uninitialized CUDA devices are not touched (torch.manual_seed would
    queue a lazy CUDA seed that fork_rng cannot restore)."""
    class _Ctx:
        def __enter__(self):
            self.devs = _all_rng_devices()
            self.f = torch.random.fork_rng(devices=self.devs)
            self.f.__enter__()
            torch.default_generator.manual_seed(seed)
            for d in self.devs:
                with torch.cuda.device(d):
                    torch.cuda.manual_seed(seed)

        def __exit__(self, *exc):
            return self.f.__exit__(*exc)
    return _Ctx()


class _Unconstrain(Messenger):
    """At each listed latent site: build T from the site's (already plate-broadcast) support,
    set the value to T(u) and accumulate log|det J| via ``reduce``."""

    def __init__(self, us: dict, reduce):
        super().__init__()
        self.us = us
        self.reduce = reduce
        self.ladj = None

    def _pyro_sample(self, msg):
        name = msg["name"]
        if name not in self.us:
            return
        t = _support_transform(msg["fn"], name)
        u = self.us[name]
        z = t(u)
        j = self.reduce(t.log_abs_det_jacobian(u, z), name)
        self.ladj = j if self.ladj is None else self.ladj + j
        msg["value"] = z
        msg["is_observed"] = True


class PyroModelPath:
    """Flattened unconstrained parametrization of a Pyro model's latents, with batched
    log prior (incl. Jacobians), log-likelihood and exact prior draws.

    ``log_prior(u)``, ``log_likelihood(u)``: (N, D) -> (N,). ``sample_prior(n, generator=...)``.
    ``constrain(u)``: (..., D) -> {site: (..., *site_shape)}.
    """

    def __init__(self, model, model_args=(), model_kwargs=None, max_plate_nesting: Optional[int] = None,
                 vectorize: bool = True, check: bool = True, device="cpu",
                 dtype: torch.dtype = torch.float64):
        self.model = model
        self.args = tuple(model_args)
        self.kwargs = dict(model_kwargs or {})
        self.vectorize = vectorize
        self.device = torch.device(device)
        self.dtype = dtype
        with _seeded(0), poutine.block(), pyro.validation_enabled(False):
            tr = poutine.trace(model).get_trace(*self.args, **self.kwargs)
        self.sites: list[_Site] = []
        P, off = 0, 0
        for name, s in tr.nodes.items():
            if s["type"] != "sample" or site_is_subsample(s):
                continue
            for f in s["cond_indep_stack"]:
                if f.vectorized:
                    P = max(P, -f.dim)
                if getattr(f, "full_size", None) is not None and f.full_size != f.size:
                    raise PyroModelError(f"site {name!r}: subsampling plates are not supported")
            if not _is_latent(s):
                continue
            fn = s["fn"]
            if fn.support.is_discrete or getattr(fn, "has_enumerate_support", False):
                raise PyroModelError(
                    f"latent site {name!r} is discrete; nrptorch.pyro v1 supports continuous latents "
                    f"only. Marginalize it in the model (e.g. a mixture likelihood).")
            scale = s["scale"]
            bad = _improper_prior(fn)
            if (bad or s["mask"] is not None
                    or not (isinstance(scale, (int, float)) and scale == 1.0)):
                raise PyroModelError(
                    f"latent site {name!r} has a scaled, masked or unnormalized prior (poutine.scale / "
                    f"mask / obs_mask imputation{', ' + bad if bad else ''}); the prior must be an "
                    f"exact, normalized reference")
            v = s["value"]
            bs = tuple(v.shape[:v.dim() - fn.event_dim])
            u = _support_transform(fn, name).inv(v)
            if tuple(u.shape[:len(bs)]) != bs:
                raise PyroModelError(f"site {name!r}: unexpected unconstrained shape {tuple(u.shape)}")
            self.sites.append(_Site(name, tuple(v.shape), bs, tuple(u.shape), off, int(u.numel())))
            off += int(u.numel())
        if not self.sites:
            raise PyroModelError("the model has no latent sample sites")
        if max_plate_nesting is not None:
            if max_plate_nesting < P:
                raise PyroModelError(f"max_plate_nesting={max_plate_nesting} < plate depth {P}")
            P = max_plate_nesting
        for st in self.sites:
            if len(st.batch_shape) > P:
                raise PyroModelError(
                    f"latent site {st.name!r} has batch shape {st.batch_shape} outside plates; declare "
                    f"its dims with pyro.plate or .to_event(), or pass max_plate_nesting")
        self.max_plate_nesting = P
        self.D = off
        self.names = [st.name for st in self.sites]
        self._cache = None
        self.n_invalid_states = 0  # states for which Pyro's validation raised (scored -inf)
        if check and vectorize:
            self.check_vectorization()

    # ------------------------------------------------------------ helpers
    def coordinate_names(self) -> list[str]:
        out = []
        for st in self.sites:
            out += [st.name] if st.size == 1 else [f"{st.name}[{i}]" for i in range(st.size)]
        return out

    def _split(self, u: Tensor, batched: bool) -> dict:
        """(N, D) -> {site: (N, 1.., *batch, *uevent)} for the particle plate; (D,) -> {site: ushape}."""
        out = {}
        for st in self.sites:
            piece = u[..., st.offset:st.offset + st.size]
            if batched:
                pad = (1,) * (self.max_plate_nesting - len(st.batch_shape))
                out[st.name] = piece.reshape(u.shape[0], *pad, *st.ushape)
            else:
                out[st.name] = piece.reshape(st.ushape)
        return out

    def _per_particle(self, lp: Tensor, N: int, name: str) -> Tensor:
        P = self.max_plate_nesting
        if lp.dim() < P + 1:  # does not vary across particles
            return lp.sum().expand(N)
        if lp.dim() > P + 1:
            raise PyroModelError(f"site {name!r}: log-density has {lp.dim()} batch dims, more than "
                                 f"max_plate_nesting + 1 = {P + 1}")
        return lp.reshape(lp.shape[0], -1).sum(1).expand(N)

    def _particle_model(self, N: int):
        P = self.max_plate_nesting

        def wrapped(*a, **k):
            with pyro.plate(PARTICLE_PLATE, N, dim=-(P + 1)):
                return self.model(*a, **k)
        return wrapped

    def _run(self, u: Tensor, batched: bool, validate: bool = True, score: bool = True):
        """Trace the model with every latent set to T(u); returns (trace, summed log|det J|).
        With ``validate`` Pyro's distribution validation is on (it raises ValueError for an
        invalid parameter or a value outside the support)."""
        if batched:
            N = u.shape[0]
            h = _Unconstrain(self._split(u, True), lambda j, n: self._per_particle(j, N, n))
            fn = self._particle_model(N)
        else:
            h = _Unconstrain(self._split(u, False), lambda j, n: j.sum())
            fn = self.model
        with poutine.block(), pyro.validation_enabled(validate):
            tr = poutine.trace(h(fn)).get_trace(*self.args, **self.kwargs)
            missing = {n for n in self.names if n not in tr.nodes}
            if missing:
                raise PyroModelError(f"latent sites {sorted(missing)} did not appear (dynamic structure)")
            if score:
                tr.compute_log_prob()
        return tr, h.ladj

    def _score(self, tr, ladj, N: Optional[int], u: Tensor):
        red = (lambda lp, n: self._per_particle(lp, N, n)) if N is not None else (lambda lp, n: lp.sum())
        lp = ladj.to(u.dtype)
        ll = torch.zeros_like(lp)
        latent = set(self.names)
        for name, s in tr.nodes.items():
            if s["type"] != "sample" or site_is_subsample(s):
                continue
            if name in latent:
                lp = lp + red(s["log_prob"], name).to(u.dtype)
            elif _is_latent(s):
                raise PyroModelError(f"site {name!r} appeared that was not in the prototype trace "
                                     f"(dynamic model structure is not supported)")
            elif _is_scored_observation(s):
                ll = ll + red(s["log_prob"], name).to(u.dtype)
        return lp, ll

    def _invalid_state(self, row: Tensor) -> tuple[Tensor, Tensor]:
        """One state for which Pyro's validation raised (validation ignores masks). Re-run without
        validation and check this single state:
        - log prior: kept when every latent value lies in its support and every prior parameter is
          valid (always the case for exact prior draws), else -inf;
        - log-likelihood: -inf if a distribution constructor rejected a parameter (re-run with
          validation on but without scoring); otherwise the sum over observed sites, -inf if an
          UNMASKED observation lies outside its support (site masks from poutine.mask and
          distribution masks both exempt entries: Pyro's value validation ignores masks).
        If the unvalidated re-run itself fails (e.g. a non-PD covariance), both are -inf. Results
        are attached to ``row``'s autograd graph (zero gradient), so gradient explorers reject."""
        ninf = torch.full((), float("-inf"), dtype=row.dtype, device=row.device)
        lp, ll = ninf, ninf
        try:  # constructor-time checks only (no scoring): did an invalid parameter raise?
            self._run(row, batched=False, validate=True, score=False)
            bad_param = False
        except ValueError as e:
            if not _is_validation_error(e):
                raise
            bad_param = True
        try:
            tr, ladj = self._run(row, batched=False, validate=False)
            ok = all(bool(tr.nodes[n]["fn"].support.check(tr.nodes[n]["value"]).all())
                     and _all_params_valid(tr.nodes[n]["fn"]) for n in self.names)
            lp_all, ll_all = self._score(tr, ladj, None, row[None])
            if ok and bool(torch.isfinite(lp_all)):
                lp = lp_all
            if not bad_param and all(_observed_site_valid(s) for s in tr.nodes.values()
                                     if _is_scored_observation(s)):
                ll = ll_all
        except Exception:  # noqa: BLE001 - the state is invalid either way
            pass
        if not (bool(torch.isfinite(lp)) and bool(torch.isfinite(ll))):
            self.n_invalid_states += 1  # counted only when the state really scores -inf
        zero = (row * 0).sum() if row.requires_grad else 0.0
        return lp + zero, ll + zero

    def _single(self, row: Tensor) -> tuple[Tensor, Tensor]:
        try:
            tr, ladj = self._run(row, batched=False)
        except ValueError as e:
            if not _is_validation_error(e):
                raise
            return self._invalid_state(row)
        return self._score(tr, ladj, None, row[None])

    # ------------------------------------------------------------ densities
    def _batched(self, u: Tensor) -> tuple[Tensor, Tensor]:
        """Batched evaluation with Pyro validation on. If validation raises, the batch is split
        in halves until the invalid states are isolated (cost O(k log N) batched calls for k
        invalid states); those get log-likelihood -inf (``_invalid_state``)."""
        try:
            tr, ladj = self._run(u, batched=True)
        except ValueError as e:
            if not _is_validation_error(e):
                raise
            if u.shape[0] == 1:
                lp, ll = self._invalid_state(u[0])
                return lp[None], ll[None]
            h = u.shape[0] // 2
            a, b = self._batched(u[:h]), self._batched(u[h:])
            return torch.cat([a[0], b[0]]), torch.cat([a[1], b[1]])
        return self._score(tr, ladj, u.shape[0], u)

    def _looped(self, u: Tensor) -> tuple[Tensor, Tensor]:
        out = [self._single(u[i]) for i in range(u.shape[0])]
        return torch.stack([o[0] for o in out]), torch.stack([o[1] for o in out])

    def densities(self, u: Tensor) -> tuple[Tensor, Tensor]:
        """(log prior_U, log-likelihood), each (N,). The last batch is cached (same tensor object,
        version, grad mode and requires_grad) so GeometricPath's two calls on one tensor trace
        the model once."""
        key = (u._version, torch.is_grad_enabled(), u.requires_grad)
        c = self._cache
        if c is not None and c[0] is u and c[1] == key:
            return c[2], c[3]
        lp, ll = self._batched(u) if self.vectorize else self._looped(u)
        self._cache = (u, key, lp, ll)
        return lp, ll

    def clear_cache(self):
        self._cache = None

    def log_prior(self, u: Tensor) -> Tensor:
        return self.densities(u)[0]

    def log_likelihood(self, u: Tensor) -> Tensor:
        return self.densities(u)[1]

    # ------------------------------------------------------------ prior draws
    def sample_prior(self, n: int, *, generator: torch.Generator, device, dtype) -> Tensor:
        """Exact prior draws in unconstrained coordinates, (n, D). Pyro samples from the global
        RNG: a seed is drawn from ``generator`` and the model runs with the global RNGs forked
        (CPU and every initialized CUDA device), so draws are deterministic given the generator
        and no global RNG state changes. Each draw is mapped to u with the support it was drawn
        from (dependent supports included)."""
        seed = int(torch.randint(0, 2 ** 62, (1,), generator=generator, device=generator.device))
        with _seeded(seed), poutine.block(), pyro.validation_enabled(False):
            if self.vectorize:
                tr = poutine.trace(self._particle_model(n)).get_trace(*self.args, **self.kwargs)
                rows = []
                for st in self.sites:
                    s = tr.nodes[st.name]
                    z = s["value"]
                    want = (n, *(1,) * (self.max_plate_nesting - len(st.batch_shape)), *st.shape)
                    if tuple(z.shape) != want:
                        raise PyroModelError(f"site {st.name!r}: prior draw shape {tuple(z.shape)}, "
                                             f"expected {want} under the particle plate")
                    rows.append(_support_transform(s["fn"]).inv(z).reshape(n, -1))
                u = torch.cat(rows, 1)
            else:
                draws = []
                for _ in range(n):
                    tr = poutine.trace(self.model).get_trace(*self.args, **self.kwargs)
                    draws.append(torch.cat([
                        _support_transform(tr.nodes[st.name]["fn"]).inv(tr.nodes[st.name]["value"]).reshape(-1)
                        for st in self.sites]))
                u = torch.stack(draws)
        return u.to(device=device, dtype=dtype)

    @torch.no_grad()
    def constrain(self, u: Tensor, chunk: int = 8192) -> dict:
        """(..., D) unconstrained -> {site: (..., *site_shape)} constrained, using each state's own
        (possibly parent-dependent) supports."""
        lead = u.shape[:-1]
        flat = u.reshape(-1, self.D)
        parts = {st.name: [] for st in self.sites}
        for i in range(0, flat.shape[0], chunk):
            x = flat[i:i + chunk]
            if self.vectorize:
                tr, _ = self._run(x, batched=True, validate=False)
                for st in self.sites:
                    parts[st.name].append(tr.nodes[st.name]["value"].reshape(x.shape[0], *st.shape))
            else:
                for row in x:
                    tr, _ = self._run(row, batched=False, validate=False)
                    for st in self.sites:
                        parts[st.name].append(tr.nodes[st.name]["value"].reshape(1, *st.shape))
        return {k: torch.cat(v).reshape(tuple(lead) + st.shape)
                for (k, v), st in zip(parts.items(), self.sites)}

    def check_vectorization(self, n: int = 8, seed: int = 1234):
        """Batched vs per-state densities on n prior draws (perturbed), on the sampler's device and
        dtype; raises if they disagree."""
        g = torch.Generator().manual_seed(seed)
        u = self.sample_prior(n, generator=g, device="cpu", dtype=torch.float64)
        u = u + 0.1 * torch.randn(u.shape, generator=g, dtype=torch.float64)
        u = u.to(device=self.device, dtype=self.dtype)
        n0 = self.n_invalid_states
        lp_b, ll_b = self._batched(u)
        lp_l, ll_l = self._looped(u)
        self.n_invalid_states = n0
        tol = 1e-10 if self.dtype == torch.float64 else 1e-4
        for what, a, b in (("log prior", lp_b, lp_l), ("log-likelihood", ll_b, ll_l)):
            same_inf = torch.isinf(a) & (a == b)
            bad = ~(torch.isclose(a, b, rtol=tol, atol=tol) | same_inf)
            if bool(bad.any()):
                raise PyroModelError(
                    f"vectorized {what} disagrees with the per-state loop (max |diff| "
                    f"{float((a - b).abs().nan_to_num(float('inf')).max()):.3g}): the model does not "
                    f"broadcast over an extra leftmost batch dim. Declare all batch dims with "
                    f"pyro.plate, pass max_plate_nesting, or use vectorize=False.")


# ---------------------------------------------------------------------- sampler
@dataclass
class PyroResult:
    samples: dict  # site -> (S, B, *site_shape), constrained
    unconstrained: Tensor  # (S, B, D)
    diagnostics: dict  # sampler summary (round trips, barrier, ...)
    site_summary: dict  # site -> worst coordinate: min ess_bulk / ess_tail, max rhat
    warmup: dict = field(default_factory=dict)
    state: Any = None
    coordinate_names: list = field(default_factory=list)
    evidence: Any = None  # nrptorch.evidence.EvidenceResult: log marginal likelihood of the model

    @property
    def log_evidence(self) -> float:
        """Stepping-stone estimate of the model's log marginal likelihood (the path runs from
        the prior to the posterior). All estimators: ``evidence``."""
        return self.evidence.log_z

    def to_arviz(self):
        """ArviZ data with one chain per ladder (with an ensemble explorer, chains of one ensemble
        are not independent)."""
        import inspect

        import arviz as az
        post = {k: v.detach().cpu().numpy().swapaxes(0, 1) for k, v in self.samples.items()}
        if "posterior" in inspect.signature(az.from_dict).parameters:  # ArviZ < 1.0
            return az.from_dict(posterior=post)
        return az.from_dict({"posterior": post})


class NRPTPyro:
    """NRPT for a Pyro model: ``NRPTPyro(model, model_args=(data,)).run(warmup, n_sweeps)``.

    The model's data tensors must live on ``device`` with dtype ``dtype``.
    """

    def __init__(self, model, model_args=(), model_kwargs=None, *, n_temperatures: int = 32,
                 n_ladders: Optional[int] = None, explorer="rwm", n_local_steps: int = 1,
                 n_leapfrog: int = 8, ensemble_size: Optional[int] = None, exchange: str = "deo",
                 device="cpu",
                 dtype: torch.dtype = torch.float64, seed: int = 0,
                 max_plate_nesting: Optional[int] = None, vectorize: bool = True, check: bool = True):
        self.model_path = PyroModelPath(model, model_args, model_kwargs, max_plate_nesting,
                                        vectorize, check, device=device, dtype=dtype)
        mp = self.model_path
        self.path = GeometricPath(mp.log_prior, mp.sample_prior, log_likelihood=mp.log_likelihood)
        from .api import make_explorer
        ex = make_explorer(explorer, mp.D, n_leapfrog) if isinstance(explorer, str) else explorer
        if getattr(ex, "ensemble", False):  # as in nrptorch.sample
            W = ensemble_size if ensemble_size is not None else max(2 * mp.D, 4)
            B = n_ladders if n_ladders is not None else 4 * W
        else:
            if ensemble_size is not None:
                raise ValueError("ensemble_size applies only to ensemble explorers")
            W, B = None, (n_ladders if n_ladders is not None else 8)
        self.sampler = NRPT(self.path, ex, n_temperatures=n_temperatures, n_ladders=B,
                            n_local_steps=n_local_steps, exchange=exchange, device=device,
                            dtype=dtype, seed=seed, ensemble_size=W)

    def run(self, warmup: int = 2048, n_sweeps: int = 4096, thin: int = 1,
            adaptation: Optional[AdaptationConfig] = None) -> PyroResult:
        s = self.sampler
        self.model_path.clear_cache()
        n_invalid0 = self.model_path.n_invalid_states
        st = s.initialize()
        st, winfo = s.warmup(st, warmup, adaptation=adaptation or AdaptationConfig())
        res = s.sample(st, n_sweeps, thin=thin)
        u = res.samples  # (S, B, D)
        names = self.model_path.coordinate_names()
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            units = res.independent_units()  # ensembles: ensemble means
        per = summarize(units, names) if units.shape[0] >= 4 and units.shape[1] >= 2 else {}
        site_summary = {}
        for st_ in self.model_path.sites:
            keys = [k for k in names if k == st_.name or k.startswith(st_.name + "[")]
            if per and keys:
                site_summary[st_.name] = dict(
                    ess_bulk=min(per[k]["ess_bulk"] for k in keys),
                    ess_tail=min(per[k]["ess_tail"] for k in keys),
                    rhat=max(per[k]["rhat"] for k in keys))
        diag = dict(res.diagnostics)
        diag["invalid_states"] = self.model_path.n_invalid_states - n_invalid0
        if diag["invalid_states"]:
            import warnings
            warnings.warn(f"{diag['invalid_states']} evaluated states raised a Pyro validation error "
                          f"(invalid parameter or observation outside the support) and were scored "
                          f"log-likelihood -inf; check that this is the model's intended zero-density "
                          f"region", stacklevel=2)
        return PyroResult(samples=self.model_path.constrain(u), unconstrained=u,
                          diagnostics=diag, site_summary=site_summary,
                          warmup=winfo, state=res.state, coordinate_names=names,
                          evidence=res.evidence)
