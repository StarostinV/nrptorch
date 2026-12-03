"""Ensemble explorers, kernel mixtures and the Untempered sampler (docs/design/ENSEMBLE_DESIGN.md section 5)."""

import math
import sys
import warnings
from pathlib import Path

import pytest
import torch

from conftest import GaussianModel
from nrptorch import (HMC, MALA, NRPT, AdaptationConfig, Cycle, DEMove, DiagNormalReference, GeometricPath,
                      Mixture, RandomWalkMH, StretchMove, Untempered, sweep_kernel)
from nrptorch.mixture import run_local
from scalar_reference import scalar_ensemble_local, scalar_sweep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import ensemble as bench  # noqa: E402  (bitwise-checked against panpe's torchemcee)

F64 = torch.float64


# ----------------------------------------------------------------------------- helpers
def product_law_zmax(x, mus, vs):
    """Max |z| over means, covariances, 4th moments and mixed 4th moments of independent
    normal coordinates (x: (B, P); mus, vs: (P,)), as in test_invariance."""
    B, P = x.shape
    sig = torch.diag(vs)
    zm = (x.mean(0) - mus) / (vs / B).sqrt()
    c = x - mus
    cov = c.T @ c / B
    sd = ((torch.outer(vs, vs) + sig ** 2) / B).sqrt()
    zc = (cov - sig) / sd
    zz = c / vs.sqrt()
    z4 = ((zz ** 4).mean(0) - 3) / math.sqrt(96 / B)
    m22 = (zz ** 2).T @ (zz ** 2) / B
    off = ~torch.eye(P, dtype=torch.bool)
    z22 = (m22[off] - 1) / math.sqrt(8 / B)
    return max(float(zm.abs().max()), float(zc.triu().abs().max()), float(z4.abs().max()),
               float(z22.abs().max()))


class CorrGauss:
    """Target N(m, S) with correlation 0.8 (D = 2), reference N(0, 3^2 I)."""

    def __init__(self, shift=0.0):
        self.m = torch.tensor([1.0 + shift, -0.5], dtype=F64)
        self.S = torch.tensor([[1.0, 0.8 * 0.5], [0.8 * 0.5, 0.25]], dtype=F64)
        self.P = torch.linalg.inv(self.S)
        self.ref = DiagNormalReference(torch.zeros(2, dtype=F64), torch.full((2,), 3.0, dtype=F64))

    def log_p(self, x):
        d = x - self.m.to(x)
        return -0.5 * ((d @ self.P.to(x)) * d).sum(-1)

    def path(self):
        return GeometricPath(self.ref.log_prob, self.ref.sample, log_target=self.log_p)

    def draws(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        return self.m + torch.randn(n, 2, generator=g, dtype=F64) @ torch.linalg.cholesky(self.S).T


def whiten_zmax(x, cg):
    """Product-law statistics after whitening the correlated target."""
    Linv = torch.linalg.inv(torch.linalg.cholesky(cg.S))
    z = (x - cg.m) @ Linv.T
    return product_law_zmax(z, torch.zeros(2, dtype=F64), torch.ones(2, dtype=F64))


def _ens_path(gauss):
    p = gauss.path()
    return p, (lambda y, g=None: GeometricPath.tempered(*p.components(y, g), torch.ones(y.shape[0], dtype=y.dtype)))


# ------------------------------------------------------- 1. kernels vs the benchmark code
@pytest.mark.parametrize("move,D", [("stretch", 2), ("de", 2), ("stretch", 3), ("de", 3)])
def test_kernel_matches_benchmark_bitwise(move, D):
    gauss = GaussianModel(D=D)
    E, W = 6, 8
    path, lp = _ens_path(gauss)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(E * W, D, generator=g, dtype=F64) * 1.5
    lq, sc = path.components(x)
    ex = StretchMove() if move == "stretch" else DEMove()
    coords, logp = x.view(E, W, D).clone(), lp(x).view(E, W)
    for _ in range(5):
        rand = ex.draw(E * W, D, g, "cpu", F64, layout=(E, W, 1))
        one = torch.ones(E * W, dtype=F64)
        x, lq, sc, acc, bad = ex.kernel(path, x, lq, sc, one, one, torch.ones(E * W, D, dtype=F64), rand,
                                        layout=(E, W, 1))
        step = bench.stretch_step if move == "stretch" else bench.de_step
        coords, logp, acc_b, nb = step(coords, logp, lp, rand)
        assert torch.equal(x, coords.reshape(E * W, D))
        assert torch.equal(acc, acc_b.reshape(-1))
        assert int(bad.sum()) == int(nb)
    assert 0 < int(acc.sum()) < E * W  # the comparison is not vacuous


# --------------------------------------------- 2. vectorized NRPT sweep vs scalar loops
@pytest.mark.parametrize("move,grouped", [("stretch", False), ("de", False), ("stretch", True), ("de", True)])
def test_nrpt_ensemble_sweep_matches_scalar_reference(gauss, move, grouped):
    K, W = 4, 4
    if grouped:
        ys = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=F64)
        path = GeometricPath(gauss.prior.log_prob, gauss.prior.sample, grouped=True,
                             log_likelihood=lambda x, g: (-0.5 * ((x - ys.to(x)[g]) / 0.5) ** 2).sum(-1))
        B, kw = 16, dict(n_groups=2)
    else:
        path, B, kw = gauss.path(), 12, {}
    ex = StretchMove() if move == "stretch" else DEMove()
    s = NRPT(path, ex, n_temperatures=K, n_ladders=B, n_local_steps=2, ensemble_size=W, dtype=F64, seed=9, **kw)
    st = s.initialize()
    g = torch.Generator().manual_seed(1)
    step = 0.5 + torch.rand(*st.step_size.shape, generator=g, dtype=F64)
    st = st.replace(step_size=step)
    moved = 0
    for _ in range(4):
        rand = s.draw_randomness(st)
        ref = scalar_sweep(s.path, st, rand,
                           local=lambda st0: scalar_ensemble_local(s.path, st0, rand.local, W, move))
        new = sweep_kernel(s.path, s.explorer, st, rand, s.pairs, s.W)
        for a, b in zip((new.x, new.log_q, new.score, new.replica_id), ref):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        moved += int(new.diagnostics.local_accepts.sum() - st.diagnostics.local_accepts.sum())
        st = new
    assert moved > 0


# ------------------------------------------------------------- 3. product-law invariance
def _explorer(name):
    return {
        "stretch": StretchMove(),
        "de": DEMove(),
        "de_mix": Mixture([(DEMove(gamma0=1.0, adapt=False), 0.1), (DEMove(), 0.9)]),
        "de_rwm_mix": Mixture([(DEMove(), 0.5), (RandomWalkMH(0.6), 0.5)]),
        "rwm_hmc_mix": Mixture([(RandomWalkMH(0.6), 0.5), (HMC(0.3, n_leapfrog=3), 0.5)]),
        "rwm_hmc_call": Mixture([(RandomWalkMH(0.6), 0.5), (HMC(0.3, n_leapfrog=3), 0.5)], select="call"),
        "rwm_hmc_cycle": Cycle([RandomWalkMH(0.6), HMC(0.3, n_leapfrog=3)]),
        "stretch_mala_cycle": Cycle([StretchMove(), MALA(0.4)]),
    }[name]


@pytest.mark.parametrize("name", ["stretch", "de", "de_mix", "de_rwm_mix", "rwm_hmc_mix", "rwm_hmc_call",
                                  "rwm_hmc_cycle", "stretch_mala_cycle"])
def test_nrpt_product_law_preserved(gauss, name):
    B, K, W = 40000, 4, 8
    ex = _explorer(name)
    kw = dict(ensemble_size=W) if getattr(ex, "ensemble", False) else {}
    s = NRPT(gauss.path(), ex, n_temperatures=K, n_ladders=B, dtype=F64, seed=13, **kw)
    x0 = gauss.exact_draws(s.betas, B, torch.Generator().manual_seed(7))
    st = s.initialize(x0)
    for _ in range(3):
        st = s.sweep(st)
    mus, vs = zip(*(gauss.tempered_moments(float(b)) for b in s.betas))
    zmax = product_law_zmax(st.x.reshape(B, -1), torch.cat(mus), torch.cat(vs))
    assert zmax < 5.0, zmax
    d = st.diagnostics
    assert int(d.edge_accepts.sum()) > 0.1 * B
    assert int(d.local_accepts.sum()) > 0.05 * int(d.local_attempts.sum())
    if getattr(ex, "n_components", 1) > 1 and getattr(ex, "select", "unit") == "unit":
        # every component ran and accepted (with select="call" only 3 draws were made)
        assert (d.component_local_accepts[0, 1:].sum(0) > 0).all()


# ----------------------------------------------------------- kernel-level mixture identities
@pytest.mark.parametrize("ensemble", [False, True])
def test_mixture_equals_components_on_their_units(gauss, ensemble):
    """Mixture output = each component's own full-batch output on the units that chose it
    (rows / ensembles are independent given the randomness)."""
    path = gauss.path()
    E, W, S = 5, 4, 3
    N, D = E * W * S, gauss.D
    g = torch.Generator().manual_seed(2)
    x = torch.randn(N, D, generator=g, dtype=F64)
    lq, sc = path.components(x)
    beta = torch.rand(N, generator=g, dtype=F64)
    pre = 0.5 + torch.rand(N, D, generator=g, dtype=F64)
    comps = [DEMove(), StretchMove()] if ensemble else [RandomWalkMH(), HMC(n_leapfrog=3)]
    mix = Mixture([(comps[0], 0.4), (comps[1], 0.6)])
    layout = (E, W, S)
    rand = mix.draw(N, D, g, "cpu", F64, layout=layout)
    step = 0.3 + torch.rand(N, 2, generator=g, dtype=F64)
    out = mix.kernel(path, x, lq, sc, beta, step, pre, rand, layout=layout)
    choice = rand[0]
    if ensemble:
        from nrptorch.ensemble import ensemble_rows
        row_choice = torch.empty(N, dtype=torch.int64)
        row_choice[ensemble_rows(layout, "cpu").reshape(-1)] = choice.repeat_interleave(W)
    else:
        row_choice = choice
    assert 0 < int(row_choice.sum()) < N
    for m, c in enumerate(comps):
        kw = dict(layout=layout) if ensemble else {}
        full = c.kernel(path, x, lq, sc, beta, step[:, m], pre, rand[1][m], **kw)
        sel = row_choice == m
        for a, b in zip(out[:3], full[:3]):
            assert torch.equal(a[sel], b[sel])
        assert torch.equal(out[3][sel, m], full[3][sel])
        assert torch.equal(out[5][:, m], sel)


def test_cycle_equals_sequential_components(gauss):
    path = gauss.path()
    N, D = 30, gauss.D
    g = torch.Generator().manual_seed(5)
    x = torch.randn(N, D, generator=g, dtype=F64)
    lq, sc = path.components(x)
    beta, pre = torch.rand(N, generator=g, dtype=F64), torch.ones(N, D, dtype=F64)
    comps = [RandomWalkMH(), MALA()]
    cyc = Cycle(comps)
    rand = cyc.draw(N, D, g, "cpu", F64)
    step = torch.full((N, 2), 0.5, dtype=F64)
    out = cyc.kernel(path, x, lq, sc, beta, step, pre, rand)
    y, lqy, scy = x, lq, sc
    for m, c in enumerate(comps):
        y, lqy, scy, a, _ = c.kernel(path, y, lqy, scy, beta, step[:, m], pre, rand[m])
        assert torch.equal(out[3][:, m], a)
    assert torch.equal(out[0], y) and torch.equal(out[1], lqy) and torch.equal(out[2], scy)


# ------------------------------------------------------------------- 4. Untempered sampler
@pytest.mark.parametrize("name,W", [("rwm", None), ("mala", None), ("hmc", None), ("stretch", 8), ("de", 8),
                                    ("de_mix", 8), ("rwm_hmc_mix", None)])
def test_untempered_preserves_target_from_exact_start(name, W):
    cg = CorrGauss()
    C = 40000
    ex = {"rwm": RandomWalkMH(0.4), "mala": MALA(0.3), "hmc": HMC(0.2, n_leapfrog=4)}.get(name) or _explorer(name)
    u = Untempered(cg.path(), ex, n_chains=C, ensemble_size=W, dtype=F64, seed=4)
    st = u.initialize(cg.draws(C, 11))
    for _ in range(3):
        st = u.sweep(st)
    assert whiten_zmax(st.x, cg) < 5.0
    assert int(st.diagnostics.local_accepts.sum()) > 0.05 * int(st.diagnostics.local_attempts.sum())


@pytest.mark.parametrize("name,W", [("rwm", None), ("hmc", None), ("de", 8), ("de_mix", 8)])
def test_untempered_converges_with_adaptation(name, W):
    cg = CorrGauss()
    C = 256
    ex = {"rwm": RandomWalkMH(0.1), "hmc": HMC(0.05, n_leapfrog=4)}.get(name) or _explorer(name)
    u = Untempered(cg.path(), ex, n_chains=C, ensemble_size=W, dtype=F64, seed=1)
    st = u.initialize()
    st, info = u.warmup(st, 600, adapt_local=True)
    res = u.sample(st, 400, thin=2)
    flat = res.samples.reshape(-1, 2)
    torch.testing.assert_close(flat.mean(0), cg.m, atol=0.06, rtol=0)
    torch.testing.assert_close(torch.cov(flat.T), cg.S, atol=0.06, rtol=0)
    rate = info["final_round"]["component_accept"]  # (G,M) last warmup round (NaN: never attempted)
    targets = [getattr(c, "target_accept", 0.234) for c in getattr(ex, "components", [ex])]
    for m, (c, t) in enumerate(zip(getattr(ex, "components", [ex]), targets)):
        if c.adapt:
            assert abs(float(rate[0, m]) - t) < 0.08, (m, float(rate[0, m]), t)


def test_mixture_tunes_only_adaptive_components():
    cg = CorrGauss()
    ex = Mixture([(DEMove(gamma0=1.0, adapt=False), 0.2), (DEMove(), 0.8)])
    u = Untempered(cg.path(), ex, n_chains=64, ensemble_size=8, dtype=F64, seed=2)
    st = u.initialize()
    assert st.step_size.shape == (1, 2)
    st, _ = u.warmup(st, 500, adapt_local=True)
    assert float(st.step_size[0, 0]) == 1.0  # fixed jump move untouched (incl. precond resets)
    assert float(st.step_size[0, 1]) != 1.0
    # NRPT: the same per-component tuning, step sizes (K, M)
    s = NRPT(cg.path(), ex, n_temperatures=4, n_ladders=32, ensemble_size=8, dtype=F64, seed=2)
    st = s.initialize()
    assert st.step_size.shape == (4, 2)
    st, info = s.warmup(st, 400, adapt_schedule=True, adapt_local=True)
    assert (st.step_size[:, 0] == 1.0).all()
    assert (st.step_size[1:, 1] != 1.0).all()
    assert info["final_round"]["component_local_accept_rate"].shape == (4, 2)


def test_untempered_grouped_targets():
    a, b = CorrGauss(), CorrGauss(shift=3.0)
    ms = torch.stack([a.m, b.m])

    def log_t(x, g):
        d = x - ms.to(x)[g]
        return -0.5 * ((d @ a.P.to(x)) * d).sum(-1)

    path = GeometricPath(a.ref.log_prob, a.ref.sample, log_target=log_t, grouped=True)
    for ex, W in ((HMC(0.1, n_leapfrog=4), None), (DEMove(), 8)):
        u = Untempered(path, ex, n_chains=256, n_groups=2, ensemble_size=W, dtype=F64, seed=3)
        st, _ = u.warmup(u.initialize(), 500, adapt_local=True)
        assert st.step_size.shape[0] == 2 and st.precond_diag.shape == (2, 2)
        res = u.sample(st, 300)
        for g in range(2):
            m = res.samples[:, g * 128:(g + 1) * 128].reshape(-1, 2).mean(0)
            torch.testing.assert_close(m, ms[g], atol=0.08, rtol=0)


@pytest.mark.parametrize("ex,W", [(RandomWalkMH(0.5), None), (Mixture([(DEMove(), 0.5), (RandomWalkMH(0.5), 0.5)]), 8)])
def test_untempered_checkpoint_resume_is_exact(ex, W, tmp_path):
    cg = CorrGauss()

    def make():
        return Untempered(cg.path(), ex, n_chains=32, ensemble_size=W, dtype=F64, seed=8)

    u = make()
    st, _ = u.warmup(u.initialize(), 50, adapt_local=True)
    full = u.sample(st, 30, thin=3)
    u = make()
    st, _ = u.warmup(u.initialize(), 50, adapt_local=True)
    a = u.sample(st, 13, thin=3)
    torch.save(u.checkpoint(a.state), tmp_path / "c.pt")
    v = make()
    b = v.sample(v.restore(torch.load(tmp_path / "c.pt")), 17, thin=3)
    assert torch.equal(torch.cat([a.samples, b.samples]), full.samples)


def test_nrpt_checkpoints_v6_roundtrip_and_v5_restore(gauss, tmp_path):
    ex = Mixture([(DEMove(), 0.5), (RandomWalkMH(0.5), 0.5)])

    def make(e=ex, **kw):
        return NRPT(gauss.path(), e, n_temperatures=4, n_ladders=16, dtype=F64, seed=6, **kw)

    s = make(ensemble_size=8)
    st = s.initialize()
    for _ in range(5):
        st = s.sweep(st)
    ck = s.checkpoint(st)
    assert ck["version"] == 6
    s2 = make(ensemble_size=8)
    st2 = s2.restore(ck)
    assert torch.equal(s.sweep(st).x, s2.sweep(st2).x)
    # a version-5 checkpoint (single explorer, written before component counters existed)
    r = make(RandomWalkMH(0.5))
    st = r.initialize()
    for _ in range(3):
        st = r.sweep(st)
    ck = r.checkpoint(st)
    ck5 = dict(version=5, rng=ck["rng"], config={k: v for k, v in ck["config"].items() if k != "W"})
    sd = dict(ck["state"])
    sd["diagnostics"] = {k: v for k, v in sd["diagnostics"].items() if not k.startswith("component_")}
    ck5["state"] = sd
    r2 = make(RandomWalkMH(0.5))
    st5 = r2.restore(ck5)
    assert torch.equal(st5.diagnostics.component_local_accepts[..., 0], st.diagnostics.group_local_accepts)
    assert torch.equal(r.sweep(st).x, r2.sweep(st5).x)


# --------------------------------------------------------------------------- 6. guards
def test_layout_guards(gauss):
    p = gauss.path()
    with pytest.raises(ValueError, match="pass ensemble_size"):
        NRPT(p, DEMove(), n_temperatures=3, n_ladders=8)
    with pytest.raises(ValueError, match="only used with ensemble"):
        NRPT(p, RandomWalkMH(), n_temperatures=3, n_ladders=8, ensemble_size=4)
    with pytest.raises(ValueError, match="must divide"):
        NRPT(p, StretchMove(), n_temperatures=3, n_ladders=12, ensemble_size=8)
    with pytest.raises(ValueError, match="even"):
        Untempered(p, StretchMove(), n_chains=10, ensemble_size=5)
    with pytest.raises(ValueError, match="2 \\* D"):
        NRPT(p, StretchMove(), n_temperatures=3, n_ladders=8, ensemble_size=2, dtype=F64).initialize()
    ys = torch.zeros(2, 2, dtype=F64)
    gp = GeometricPath(gauss.prior.log_prob, gauss.prior.sample, grouped=True,
                       log_likelihood=lambda x, g: -((x - ys.to(x)[g]) ** 2).sum(-1))
    with pytest.raises(ValueError, match="never spans two groups"):  # 12 ladders / 2 groups = 6, W = 4
        NRPT(gp, DEMove(), n_temperatures=3, n_ladders=12, n_groups=2, ensemble_size=4)
    with pytest.raises(ValueError, match="nested"):
        Mixture([(Cycle([RandomWalkMH(), MALA()]), 1.0), (RandomWalkMH(), 1.0)])
    with pytest.raises(ValueError, match="no step size"):
        StretchMove(adapt=True)


# ------------------------------------------------------------- 7. independent units
def test_independent_units_are_ensembles():
    cg = CorrGauss()
    u = Untempered(cg.path(), DEMove(), n_chains=32, ensemble_size=8, dtype=F64, seed=0)
    res = u.sample(u.initialize(), 6)
    units = res.independent_units()
    assert units.shape == (6, 4, 2)
    torch.testing.assert_close(units[:, 1], res.samples[:, 8:16].mean(1))
    # perfectly correlated walkers: the units do not multiply them into extra chains
    clone = type(res)(samples=res.samples[:, :1].expand(6, 32, 2), state=res.state, diagnostics={},
                      ensemble_size=8)
    assert clone.independent_units().shape[1] == 4
    small = type(res)(samples=res.samples[:, :16], state=res.state, diagnostics={}, ensemble_size=8)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        small.independent_units()
    assert any("independent unit" in str(x.message) for x in w)
    # no ensemble: chains are the units
    r2 = Untempered(cg.path(), RandomWalkMH(), n_chains=8, dtype=F64).sample(
        Untempered(cg.path(), RandomWalkMH(), n_chains=8, dtype=F64).initialize(), 2)
    assert r2.independent_units().shape == (2, 8, 2)


def test_run_local_counts_single_explorer(gauss):
    path = gauss.path()
    N, D = 40, gauss.D
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N, D, generator=g, dtype=F64)
    lq, sc = path.components(x)
    ex = RandomWalkMH()
    rands = [ex.draw(N, D, g, "cpu", F64) for _ in range(3)]
    one, pre = torch.ones(N, dtype=F64), torch.ones(N, D, dtype=F64)
    xo, _, _, att, acc, _ = run_local(path, ex, x, lq, sc, one, one * 0.5, pre, rands)
    y, lqy, scy, n_acc = x, lq, sc, torch.zeros(N, dtype=torch.int64)
    for r in rands:  # the same steps by hand
        y, lqy, scy, a, _ = ex.kernel(path, y, lqy, scy, one, one * 0.5, pre, r)
        n_acc += a
    assert att.shape == (N, 1) and (att == 3).all()
    assert torch.equal(acc[:, 0], n_acc) and torch.equal(xo, y)
    assert 0 < int(n_acc.sum()) < 3 * N


# ------------------------------------------------------------ review round 1 (codex)
@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_fixed_and_unused_steps_stay_exact(dtype):
    """adapt=False and never-chosen components keep their step size bit-exactly (no log/exp
    round trip); 0.1 is not exactly representable, unlike 1.0."""
    cg = CorrGauss()
    path = GeometricPath(cg.ref.log_prob, cg.ref.sample, log_target=lambda x: cg.log_p(x.double()).to(x.dtype))
    ex = Mixture([(RandomWalkMH(0.1, adapt=False), 0.5), (MALA(0.3), 0.5), (HMC(0.2, n_leapfrog=2), 0.0)])
    cfg = AdaptationConfig(adapt_schedule=False, adapt_precond=False)  # no round resets for the unused one
    u = Untempered(path, ex, n_chains=32, dtype=dtype, seed=1)
    st0 = u.initialize()
    st, _ = u.warmup(st0, 200, adaptation=cfg)
    assert torch.equal(st.step_size[:, 0], st0.step_size[:, 0])
    assert torch.equal(st.step_size[:, 2], st0.step_size[:, 2])
    assert not torch.equal(st.step_size[:, 1], st0.step_size[:, 1])
    s = NRPT(path, ex, n_temperatures=3, n_ladders=16, dtype=dtype, seed=1)
    st0 = s.initialize()
    st, _ = s.warmup(st0, 200, adaptation=AdaptationConfig(adapt_precond=False))
    assert torch.equal(st.step_size[:, 0], st0.step_size[:, 0])
    assert torch.equal(st.step_size[:, 2], st0.step_size[:, 2])
    # with preconditioner rounds (and their step resets) the fixed move still keeps its value
    st, info = s.warmup(st0, 600, adapt_schedule=True, adapt_local=True)
    assert len(info["rounds"]) >= 2
    assert torch.equal(st.step_size[:, 0], st0.step_size[:, 0])
    # the never-chosen component is reported as never attempted, not as always rejected
    u = Untempered(path, ex, n_chains=32, dtype=dtype, seed=1)
    _, info = u.warmup(u.initialize(), 300, adapt_local=True)
    assert torch.isnan(info["final_round"]["component_accept"][0, 2])


def test_checkpoints_reject_different_tuning(gauss):
    a = Mixture([(RandomWalkMH(0.5, adapt=False), 0.5), (MALA(0.3, target_accept=0.7), 0.5)])
    b = Mixture([(RandomWalkMH(0.5), 0.5), (MALA(0.3, target_accept=0.2), 0.5)])
    for make in (lambda e: NRPT(gauss.path(), e, n_temperatures=3, n_ladders=8, dtype=F64),
                 lambda e: Untempered(gauss.path(), e, n_chains=8, dtype=F64)):
        s = make(a)
        ck = s.checkpoint(s.initialize())
        with pytest.raises(ValueError, match="tuning"):
            make(b).restore(ck)
        make(a).restore(ck)
        s1 = make(RandomWalkMH(0.5))
        with pytest.raises(ValueError, match="tuning"):
            make(RandomWalkMH(0.5, target_accept=0.4)).restore(s1.checkpoint(s1.initialize()))
        with pytest.raises(ValueError, match="tuning"):  # adapt alone
            make(RandomWalkMH(0.5, adapt=False)).restore(s1.checkpoint(s1.initialize()))


@pytest.mark.parametrize("kind,expected", [("cycle", 32), ("mixture", 16), ("single", 16)])
def test_every_nonfinite_proposal_is_counted(kind, expected):
    ref = DiagNormalReference(torch.zeros(2, dtype=F64), torch.ones(2, dtype=F64))

    def log_t(x):  # finite only at the origin: every proposal is NaN
        return torch.where((x == 0).all(-1), torch.zeros(x.shape[0], dtype=x.dtype),
                           torch.full((x.shape[0],), float("nan"), dtype=x.dtype))

    path = GeometricPath(ref.log_prob, ref.sample, log_target=log_t)
    ex = {"cycle": Cycle([RandomWalkMH(), RandomWalkMH()]),
          "mixture": Mixture([(RandomWalkMH(), 0.5), (RandomWalkMH(), 0.5)]),
          "single": RandomWalkMH()}[kind]
    u = Untempered(path, ex, n_chains=8, n_local_steps=2, dtype=F64)
    st = u.sweep(u.initialize(torch.zeros(8, 2, dtype=F64)))
    assert int(st.diagnostics.nonfinite_local) == expected  # 8 chains x 2 steps (x 2 components)
    assert (st.x == 0).all()


def test_select_call_runs_one_component_per_call():
    cg = CorrGauss()
    ex = Mixture([(RandomWalkMH(0.4), 0.5), (HMC(0.2, n_leapfrog=2), 0.5)], select="call")
    u = Untempered(cg.path(), ex, n_chains=64, dtype=F64, seed=3)
    st = u.initialize(cg.draws(64, 1))
    for _ in range(40):
        st = u.sweep(st)
    att = st.diagnostics.local_attempts[0]
    assert (att > 0).all() and (att % 64 == 0).all() and int(att.sum()) == 40 * 64


def test_mixture_weights_survive_huge_values():
    m = Mixture([(RandomWalkMH(), 1e308), (MALA(), 1e308)])
    assert m.weights == [0.5, 0.5]
    with pytest.raises(ValueError):
        Mixture([(RandomWalkMH(), float("inf")), (MALA(), 1.0)])


def test_degenerate_ensemble_start_is_rejected():
    cg = CorrGauss()
    with pytest.raises(ValueError, match="affine span"):
        Untempered(cg.path(), DEMove(), n_chains=8, ensemble_size=8, dtype=F64).initialize(torch.zeros(8, 2, dtype=F64))
    # a non-ensemble component can leave the span: allowed
    mix = Mixture([(DEMove(), 0.5), (RandomWalkMH(0.5), 0.5)])
    Untempered(cg.path(), mix, n_chains=8, ensemble_size=8, dtype=F64).initialize(torch.zeros(8, 2, dtype=F64))
    # ... unless it is never chosen
    dead = Mixture([(DEMove(), 1.0), (RandomWalkMH(0.5), 0.0)])
    with pytest.raises(ValueError, match="affine span"):
        Untempered(cg.path(), dead, n_chains=8, ensemble_size=8, dtype=F64).initialize(torch.zeros(8, 2, dtype=F64))


def test_independent_units_warn_per_group():
    a, b = CorrGauss(), CorrGauss(shift=3.0)
    ms = torch.stack([a.m, b.m])
    path = GeometricPath(a.ref.log_prob, a.ref.sample, grouped=True,
                         log_target=lambda x, g: -0.5 * (((x - ms.to(x)[g]) @ a.P.to(x)) * (x - ms.to(x)[g])).sum(-1))
    u = Untempered(path, DEMove(), n_chains=16, n_groups=2, ensemble_size=4, dtype=F64)
    res = u.sample(u.initialize(), 3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert res.independent_units().shape == (3, 4, 2)
    assert any("per target" in str(x.message) for x in w)
    # NRPT passes its group count too
    s = NRPT(path, DEMove(), n_temperatures=3, n_ladders=16, n_groups=2, ensemble_size=4, dtype=F64)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.sample(s.initialize(), 2).independent_units()
    assert any("per target" in str(x.message) for x in w)
