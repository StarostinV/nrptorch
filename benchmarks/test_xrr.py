"""Checks for the XRR target (run with the layercount venv):

    PYTHONPATH=src ../layercount/.venv/bin/python -m pytest -q benchmarks/test_xrr.py

CPU / float64 only (keeps the GPU free for timed runs).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import xrr as X  # noqa: E402

import ns_ref  # noqa: E402  (layercount, on the path via xrr)
import params as P  # noqa: E402

F64 = torch.float64


@pytest.fixture(scope="module", params=[1, 2, 4])
def problem(request):
    K = request.param
    d = X.simulate_curves(K, 6, seed=50 + K) if K != 4 else X.load_npe_testset(6)
    return K, d, X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=F64)


def test_likelihood_matches_layercount_ns_reference(problem):
    """Independent float64 numpy Parratt (ns_ref) vs the torch Abeles path."""
    K, d, pr = problem
    g = torch.Generator().manual_seed(0)
    for c in range(3):
        z = torch.tensor(d["z_true"][c], dtype=F64)[None] + 0.3 * torch.randn(20, pr.NS, generator=g, dtype=F64)
        ll = pr.log_likelihood(z, torch.full((20,), c))
        u = torch.sigmoid(z).numpy()
        full = np.concatenate([u, np.full((20, pr.DIM - pr.NS), 0.5)], 1)
        # layercount's own nested-sampling log-likelihood (unit cube -> -inf outside contrast)
        loglike = ns_ref.loglike_factory(d["q"], d["y"][c], float(d["s"][c]), K)
        ref = np.array([loglike(full[i]) for i in range(20)])
        fin = np.isfinite(ref)
        assert np.array_equal(fin, np.isfinite(pr.log_reference(z).numpy()))
        np.testing.assert_allclose(ll.numpy()[fin], ref[fin], rtol=1e-9, atol=1e-6)


def test_group_index_selects_curve(problem):
    K, d, pr = problem
    z = torch.tensor(d["z_true"][:3], dtype=F64)
    a = pr.log_likelihood(z, torch.tensor([0, 1, 2]))
    b = pr.log_likelihood(z, torch.tensor([2, 1, 0]))
    assert a[1] == b[1] and a[0] != b[0]
    # the true parameters fit their own curve better than another curve's, on average
    assert pr.log_likelihood(z[:1], torch.tensor([0])) > pr.log_likelihood(z[:1], torch.tensor([1]))


def test_reference_sampler_is_the_prior(problem):
    """u = sigmoid(z) must be uniform on the contrast-feasible cube: non-SLD coordinates
    exactly uniform; SLD block matches params.sample_unit; contrast always satisfied."""
    K, d, pr = problem
    g = torch.Generator().manual_seed(1)
    z = pr.sample_reference(40000, generator=g, device="cpu", dtype=F64)
    assert torch.isfinite(pr.log_reference(z)).all()
    u = torch.sigmoid(z).numpy()
    ref = P.sample_unit(K, 40000, np.random.default_rng(2))[:, :pr.NS]
    from scipy.stats import ks_2samp, kstest
    for j in range(pr.NS):
        if K <= j < 2 * K:
            assert ks_2samp(u[:, j], ref[:, j]).pvalue > 1e-3, j
        else:
            assert kstest(u[:, j], "uniform").pvalue > 1e-3, j


def test_log_reference_is_logistic_and_contrast_gated(problem):
    K, d, pr = problem
    z = torch.randn(1000, pr.NS, dtype=F64)
    lp = pr.log_reference(z)
    logistic = torch.distributions.TransformedDistribution(
        torch.distributions.Uniform(torch.zeros(()), torch.ones(()), validate_args=False),
        [torch.distributions.transforms.SigmoidTransform().inv])
    ref = sum(logistic.log_prob(z[:, j].float()).double() for j in range(pr.NS))
    ok = torch.isfinite(lp)
    torch.testing.assert_close(lp[ok], ref[ok], rtol=1e-5, atol=1e-4)
    rho = P.RHO_RANGE[0] + (P.RHO_RANGE[1] - P.RHO_RANGE[0]) * torch.sigmoid(z[:, K:2 * K])
    expect_ok = (rho.diff(dim=1).abs() >= P.D_RHO_MIN).all(1) if K > 1 else torch.ones(1000, dtype=torch.bool)
    assert torch.equal(ok, expect_ok)


def test_short_nrpt_run_on_xrr(problem):
    """Smoke: grouped NRPT runs on XRR with finite caches and no nonfinite events."""
    from nrptorch import NRPT, RandomWalkMH
    K, d, pr = problem
    s = NRPT(pr.path(), RandomWalkMH(0.3), n_temperatures=6, n_ladders=2 * pr.G, n_groups=pr.G,
             dtype=F64, seed=0)
    st, _ = s.warmup(s.initialize(), 150, adapt_schedule=True, adapt_local=True)
    res = s.sample(st, 50)
    assert torch.isfinite(res.state.log_q).all() and torch.isfinite(res.state.score).all()
    assert res.diagnostics["nonfinite_local"] == 0 and res.diagnostics["nonfinite_reference"] == 0


def test_batched_stretch_move_equals_torchemcee():
    """E = 1, same global RNG stream: bitwise equal chains to panpe torchemcee StretchMove."""
    from panpe.likelihood_refinement.mcmc.torchemcee import StretchMove, run_mcmc
    import ensemble as EN
    D, W, steps = 3, 16, 25
    A = torch.tensor([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]], dtype=F64)
    prec = torch.linalg.inv(A)

    def lp(x, group=None):
        return -0.5 * ((x @ prec) * x).sum(-1)
    x0 = torch.randn(W, D, generator=torch.Generator().manual_seed(3), dtype=F64)
    torch.manual_seed(123)
    np.random.seed(0)
    backend, st = run_mcmc(x0.clone(), lp, steps, moves=StretchMove(), disable_tqdm=True)
    ref_chain = backend.get_chain()  # (steps, W, D)
    torch.manual_seed(123)
    coords, logp = x0.clone()[None], lp(x0)[None]
    mine = []
    for _ in range(steps):
        rand = EN.draw_like_torchemcee(W, "cpu", F64)
        coords, logp, _, _ = EN.stretch_step(coords, logp, lp, rand)
        mine.append(coords[0].clone())
    mine = torch.stack(mine)
    assert ref_chain.shape == mine.shape
    assert torch.equal(ref_chain, mine)


def test_batched_stretch_move_targets_gaussian():
    """E independent ensembles on different Gaussians: moments match (independent ensembles)."""
    import ensemble as EN
    E, W, D = 8, 32, 3
    mus = torch.linspace(-2, 2, E, dtype=F64)[:, None].expand(E, D)
    sds = torch.linspace(0.5, 2, E, dtype=F64)

    def lp(x, group):
        return -0.5 * (((x - mus[group]) / sds[group, None]) ** 2).sum(-1)
    g = torch.Generator().manual_seed(0)
    coords = torch.randn(E, W, D, generator=g, dtype=F64) * 3
    group = torch.arange(E)
    logp = lp(coords.reshape(-1, D), group.repeat_interleave(W)).view(E, W)
    keep = []
    for t in range(6000):
        coords, logp, _, _ = EN.stretch_step(coords, logp, lp, EN.draw(E, W, g, "cpu", F64), group=group)
        if t >= 1000 and t % 10 == 0:
            keep.append(coords.clone())
    x = torch.stack(keep)  # (S, E, W, D)
    m = x.mean((0, 2))
    v = x.var(dim=(0, 2))
    assert (m - mus).abs().max() < 0.15 * sds.max(), m
    assert ((v / sds[:, None] ** 2) - 1).abs().max() < 0.15, v


@pytest.mark.parametrize("K", [1, 2, 4])
def test_mixed_precision_matches_float64_in_tails(K):
    """float32 Abeles kernel with a float64 transform vs full float64, including saturating
    coordinates (|z| up to 30, where float32 sigmoid alone gives errors ~100).
    Bound where it matters (states within 50 log units of the curve's best): < 0.05;
    everywhere: < 0.5 absolute (measured 3 Dec 2026: <= 0.041 and <= 0.44)."""
    d = X.simulate_curves(K, 4, seed=70 + K) if K != 4 else X.load_npe_testset(4)
    p32 = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=torch.float32,
                       kernel_dtype=torch.float32)  # the float32-kernel option
    p64 = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=F64)
    g = torch.Generator().manual_seed(K)
    NS = p32.NS
    z_near = torch.tensor(d["z_true"], dtype=F64).repeat_interleave(50, 0) + 0.2 * torch.randn(200, NS, generator=g, dtype=F64)
    z_tail = torch.tensor(d["z_true"], dtype=F64).repeat_interleave(50, 0)
    j = torch.randint(NS, (200,), generator=g)
    z_tail[torch.arange(200), j] = (torch.rand(200, generator=g, dtype=F64) * 2 - 1) * 30
    grp = torch.arange(4).repeat_interleave(50)
    for z in (z_near, z_tail):
        z32 = z.float()
        ok = torch.isfinite(p64.log_reference(z32.double()))
        l32 = p32.log_likelihood(z32, grp).double()
        l64 = p64.log_likelihood(z32.double(), grp)
        err = (l32 - l64).abs()
        lmax = torch.stack([l64[grp == c].max() for c in range(4)])[grp]
        near = ok & (l64 > lmax - 50)
        assert err[ok].max() < 0.5, (K, float(err[ok].max()))
        if near.any():
            assert err[near].max() < 0.05, (K, float(err[near].max()))
        assert torch.equal(torch.isfinite(p32.log_reference(z32)), ok)


def test_calibration_null_accounts_for_dependent_draws():
    """Exact posterior (= prior N(0,1), truths drawn from it). (a) codex's case: 4 independent
    exact values per curve, each repeated for a whole chain -> the naive uniform-null KS
    p-value collapses, the ESS-aware one must not. (b) AR(1) chains (phi = 0.99) of a posterior
    that is too narrow (sd 0.5) must be detected; the same chains at the right width must pass."""
    import xrr_analyze as XA
    XA.prior_sd = lambda K, n=0: np.ones(1)
    rng = np.random.default_rng(1)
    G = 300
    z_true = rng.standard_normal((G, 1))
    x = np.repeat(rng.standard_normal((G, 4))[:, :, None], 1024, 2)  # constant chains
    r = XA.calibration(x[..., None], z_true, K=1, n_null=1000)
    assert r["ks_p_naive_min"] < 1e-4 and r["ks_p_min"] > 0.05, r
    assert abs(r["indicator_ess_median"] - 4) < 0.5
    rng = np.random.default_rng(0)
    C, S, phi = 4, 1024, 0.99
    z_true = rng.standard_normal((G, 1))
    e = rng.standard_normal((G, C, S))
    x = np.empty((G, C, S))
    x[:, :, 0] = e[:, :, 0]
    for t in range(1, S):
        x[:, :, t] = phi * x[:, :, t - 1] + np.sqrt(1 - phi ** 2) * e[:, :, t]
    good = XA.calibration(x[..., None], z_true, K=1, n_null=1000)
    assert good["ks_p_min"] > 0.01, good["ks_p_min"]
    bad = XA.calibration(0.5 * x[..., None], z_true, K=1, n_null=1000)
    assert bad["ks_p_min"] < 0.005, bad["ks_p_min"]


def test_best_tracker_ignores_nonfinite_and_reports_no_winner():
    import xrr_run as XR
    d = X.simulate_curves(2, 2, seed=5)
    pr = X.XRRProblem(2, d["q"], d["y"], d["s"], device="cpu", dtype=F64)
    b = XR.Best(2, pr.NS, "cpu")
    ll = torch.tensor([[float("-inf"), float("-inf")], [float("nan"), float("inf")]], dtype=F64)
    b.update(ll, torch.zeros(2, 2, pr.NS, dtype=F64))
    c2, _ = b.chi2(pr)
    assert np.isinf(c2).all()
    b.update(torch.tensor([[-5.0, -3.0], [float("inf"), -7.0]], dtype=F64),
             torch.tensor(d["z_true"], dtype=F64)[:, None].expand(2, 2, pr.NS).clone())
    c2, _ = b.chi2(pr)
    assert np.isfinite(c2).all() and float(b.ll[1]) == -7.0


def test_calibration_all_constant_indicator_does_not_crash():
    import xrr_analyze as XA
    XA.prior_sd = lambda K, n=0: np.ones(1)
    z_true = np.zeros((50, 1))
    x = np.ones((50, 4, 64, 1))  # every draw above every truth: indicator constant everywhere
    r = XA.calibration(x, z_true, K=1, n_null=200)
    assert r["n_coords_all_constant"] == 1 and r["ks_p_min"] < 0.01


@pytest.mark.parametrize("K", [1, 2, 4])
def test_parratt_kernel_matches_panpe_abeles(K):
    """The default Parratt kernel equals panpe's abeles (via layercount's model_t) in float64,
    and stays within the float32 tolerance of it in float32."""
    d = X.simulate_curves(K, 3, seed=90 + K) if K != 4 else X.load_npe_testset(3)
    g = torch.Generator().manual_seed(K)
    for dt, rtol in ((F64, 1e-9), (torch.float32, 2e-3)):
        par = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=dt, kernel="parratt", kernel_dtype=dt)
        abl = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=dt, kernel="abeles", kernel_dtype=dt)
        z = par.sample_reference(500, generator=g, device="cpu", dtype=F64)
        Rp, Ra = par.curves(z).double(), abl.curves(z).double()
        torch.testing.assert_close(Rp, Ra, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("dt", [torch.float32, F64])
def test_parratt_is_finite_at_the_critical_edge(dt):
    """codex's case (K = 1, standard grid, float32: the slab's kz = 0 at q = 0.02) and an
    exact-critical float64 point: finite, and equal to the limit from either side."""
    q = np.linspace(0.01, 0.30, 117)
    pr = X.XRRProblem(1, q, np.ones((1, 117)), np.ones(1) * 0.1, device="cpu", dtype=dt, kernel_dtype=dt)
    z = torch.tensor([[0, -1.4129152297973633, 0, 0]], dtype=dt)
    R = pr.curves(z)
    assert torch.isfinite(R).all()
    # exact critical point in float64: rho chosen so that (q/2)^2 = 4 pi rho 1e-6 at q = 0.02
    qc = torch.tensor([[0.02]], dtype=F64)
    rho_c = (0.01 ** 2) / (4 * math.pi) * 1e6
    for drho in (0.0, 1e-9, -1e-9):
        r = X.parratt_t(qc, torch.tensor([[300.0, 12.0]], dtype=F64), torch.tensor([[10.0, 1.8, 2.0]], dtype=F64),
                        torch.tensor([[rho_c + drho, 18.8, 20.1]], dtype=F64))
        assert torch.isfinite(r).all()
        if drho == 0.0:
            r0 = r
    assert abs(float(r - r0)) < 1e-6


def test_default_kernel_is_float64_and_chunking_is_exact():
    d = X.load_npe_testset(3)
    p32 = X.XRRProblem(4, d["q"], d["y"], d["s"], device="cpu", dtype=torch.float32, chunk=7)
    p64 = X.XRRProblem(4, d["q"], d["y"], d["s"], device="cpu", dtype=F64, kernel_dtype=F64, chunk=10_000)
    g = torch.Generator().manual_seed(0)
    z = p64.sample_reference(50, generator=g, device="cpu", dtype=F64)
    grp = torch.arange(3).repeat_interleave(17)[:50]
    # same float32 states, float64 kernel in both: chunked vs unchunked agree exactly
    c32 = p32.chi2(z.float(), grp)
    c64 = p64.chi2(z.float().double(), grp)
    assert c32.dtype == F64 and torch.equal(c32, c64)


def test_batched_de_move_equals_torchemcee():
    """E = 1, same global RNG stream: bitwise equal chains to panpe torchemcee DEMove."""
    from panpe.likelihood_refinement.mcmc.torchemcee import DEMove, run_mcmc
    import ensemble as EN
    D, W, steps = 3, 16, 25
    A = torch.tensor([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]], dtype=F64)
    prec = torch.linalg.inv(A)

    def lp(x, group=None):
        return -0.5 * ((x @ prec) * x).sum(-1)
    x0 = torch.randn(W, D, generator=torch.Generator().manual_seed(3), dtype=F64)
    torch.manual_seed(321)
    np.random.seed(0)
    backend, _ = run_mcmc(x0.clone(), lp, steps, moves=DEMove(), disable_tqdm=True)
    ref_chain = backend.get_chain()
    torch.manual_seed(321)
    coords, logp = x0.clone()[None], lp(x0)[None]
    mine = []
    for _ in range(steps):
        coords, logp, _, _ = EN.de_step(coords, logp, lp, EN.draw_de_like_torchemcee(W, "cpu", F64))
        mine.append(coords[0].clone())
    assert torch.equal(ref_chain, torch.stack(mine))


def test_batched_de_move_targets_gaussian():
    import ensemble as EN
    E, W, D = 8, 32, 3
    mus = torch.linspace(-2, 2, E, dtype=F64)[:, None].expand(E, D)
    sds = torch.linspace(0.5, 2, E, dtype=F64)

    def lp(x, group):
        return -0.5 * (((x - mus[group]) / sds[group, None]) ** 2).sum(-1)
    g = torch.Generator().manual_seed(0)
    coords = torch.randn(E, W, D, generator=g, dtype=F64) * 3
    group = torch.arange(E)
    logp = lp(coords.reshape(-1, D), group.repeat_interleave(W)).view(E, W)
    keep = []
    for t in range(6000):
        coords, logp, _, _ = EN.de_step(coords, logp, lp, EN.draw_de(E, W, g, "cpu", F64), group=group)
        if t >= 1000 and t % 10 == 0:
            keep.append(coords.clone())
    x = torch.stack(keep)
    assert (x.mean((0, 2)) - mus).abs().max() < 0.15 * sds.max()
    assert ((x.var(dim=(0, 2)) / sds[:, None] ** 2) - 1).abs().max() < 0.15


# ------------------------------------------------------- gap-skipping parametrization
@pytest.mark.parametrize("K", [2, 4])
def test_gap_map_is_a_bijection_with_the_right_jacobian(K):
    d = X.simulate_curves(K, 2, seed=110 + K) if K != 4 else X.load_npe_testset(2)
    pr = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=F64, sld_param="gap")
    g = torch.Generator().manual_seed(K)
    w = 0.02 + 0.96 * torch.rand(500, K, generator=g, dtype=F64)
    rho, logL = pr.gap_forward(w)
    # always feasible, and the inverse recovers w
    assert (rho.diff(dim=1).abs() >= X.P.D_RHO_MIN - 1e-12).all()
    assert ((rho >= 6 - 1e-12) & (rho <= 16 + 1e-12)).all()
    torch.testing.assert_close(pr.gap_inverse(rho), w, rtol=0, atol=1e-12)
    # log|det d rho / d w| = log(span) + sum_k log L_k (triangular map), checked by autograd
    for i in range(5):
        J = torch.autograd.functional.jacobian(lambda v: pr.gap_forward(v[None])[0][0], w[i])
        torch.testing.assert_close(torch.linalg.slogdet(J)[1], math.log(10.0) + logL[i], rtol=0, atol=1e-10)
    # feasible u round-trips through the sampler coordinates
    u = torch.as_tensor(X.P.sample_unit(K, 300, np.random.default_rng(K))[:, :pr.NS])
    torch.testing.assert_close(pr.z_to_u(pr.u_to_z(u)), u, rtol=0, atol=1e-9)


@pytest.mark.parametrize("K", [2, 4])
def test_gap_reference_is_the_prior_and_has_no_wall(K):
    d = X.simulate_curves(K, 2, seed=120 + K) if K != 4 else X.load_npe_testset(2)
    pr = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=F64, sld_param="gap")
    g = torch.Generator().manual_seed(1)
    z = pr.sample_reference(40000, generator=g, device="cpu", dtype=F64)
    u = pr.z_to_u(z).numpy()
    ref = X.P.sample_unit(K, 40000, np.random.default_rng(2))[:, :pr.NS]
    from scipy.stats import ks_2samp
    for j in range(pr.NS):
        assert ks_2samp(u[:, j], ref[:, j]).pvalue > 1e-3, j
    # no zero-density region: finite for arbitrary (also extreme) z
    zz = torch.randn(2000, pr.NS, generator=g, dtype=F64) * 6
    assert torch.isfinite(pr.log_reference(zz)).all()
    # the density in w-coordinates is prod L_k / Z. Check with a statistic the weighting
    # changes (the mean of w is 0.5 by symmetry with or without weights): f = 1[8 <= rho_1 <= 14],
    # where L_1 is smallest (both pieces present), so E_prior[f] = E_unif-w[f prod L]/E_unif-w[prod L]
    # is clearly below the unweighted E_unif-w[f] (K = 2: 0.5625 vs 0.6).
    w_draws = torch.sigmoid(z[:, K:2 * K])
    rho_d, _ = pr.gap_forward(w_draws)
    w_unif = torch.rand(200000, K, generator=g, dtype=F64)
    rho_u, logL_u = pr.gap_forward(w_unif)
    wt = torch.exp(logL_u - logL_u.max())
    band = lambda r: ((r[:, 0] >= 8) & (r[:, 0] <= 14)).double()
    f_u = band(rho_u)
    est = float((f_u * wt).sum() / wt.sum())
    obs = float(band(rho_d).mean())
    unweighted = float(f_u.mean())
    assert abs(est - obs) < 0.012, (est, obs)  # ~4 SE of the 40k-draw estimate
    assert unweighted - obs > 0.02, (unweighted, obs)  # the statistic is sensitive to L


@pytest.mark.parametrize("K", [2, 4])
def test_gap_likelihood_equals_cube_likelihood(K):
    d = X.simulate_curves(K, 3, seed=130 + K) if K != 4 else X.load_npe_testset(3)
    cube = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=F64)
    gap = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=F64, sld_param="gap")
    g = torch.Generator().manual_seed(3)
    zg = gap.sample_reference(300, generator=g, device="cpu", dtype=F64)
    zc = cube.u_to_z(gap.z_to_u(zg))
    grp = torch.arange(3).repeat_interleave(100)
    torch.testing.assert_close(gap.log_likelihood(zg, grp), cube.log_likelihood(zc, grp), rtol=1e-12, atol=1e-8)


def test_gap_short_nrpt_run():
    from nrptorch import NRPT, RandomWalkMH
    d = X.load_npe_testset(2)
    pr = X.XRRProblem(4, d["q"], d["y"], d["s"], device="cpu", dtype=F64, sld_param="gap")
    s = NRPT(pr.path(), RandomWalkMH(0.3), n_temperatures=6, n_ladders=4, n_groups=2, dtype=F64, seed=0)
    st, _ = s.warmup(s.initialize(), 150, adapt_schedule=True, adapt_local=True)
    res = s.sample(st, 50)
    assert torch.isfinite(res.state.log_q).all() and res.diagnostics["nonfinite_local"] == 0


@pytest.mark.parametrize("sld_param", ["cube", "gap"])
def test_reference_density_matches_reference_sampler(sld_param):
    """Random-walk Metropolis on log_reference started from exact sample_reference draws must
    leave the distribution unchanged (fails if log_reference misses the gap Jacobian)."""
    from nrptorch.explorers import rwm_kernel
    from scipy.stats import ks_2samp
    K = 4
    d = X.load_npe_testset(1)
    pr = X.XRRProblem(K, d["q"], d["y"], d["s"], device="cpu", dtype=F64, sld_param=sld_param)

    class _Ref:  # target = the reference itself
        def components(self, x, group=None):
            return pr.log_reference(x), torch.zeros(len(x), dtype=F64)

        def tempered(self, lq, sc, beta):
            return lq
    g = torch.Generator().manual_seed(5)
    N = 20000
    x = pr.sample_reference(N, generator=g, device="cpu", dtype=F64)
    lq = pr.log_reference(x)
    one, zero, pd = torch.ones(N, dtype=F64), torch.zeros(N, dtype=F64), torch.ones(N, pr.NS, dtype=F64)
    for _ in range(300):
        z = torch.randn(N, pr.NS, generator=g, dtype=F64)
        lu = torch.log(torch.rand(N, generator=g, dtype=F64))
        x, lq, _, _, _ = rwm_kernel(_Ref(), x, lq, zero, one, torch.full((N,), 0.8, dtype=F64), pd, z, lu)
    fresh = pr.sample_reference(N, generator=g, device="cpu", dtype=F64)
    p = min(ks_2samp(x[:, j].numpy(), fresh[:, j].numpy()).pvalue for j in range(pr.NS))
    assert p > 1e-4, p


@pytest.mark.parametrize("dt", [torch.float32, F64])
def test_gap_saturated_coordinates_stay_in_support(dt):
    """codex case: K = 2, SLD logits (log 9, 40): rho_1 = 15, b = 0, sigmoid(40) == 1."""
    d = X.simulate_curves(2, 1, seed=140)
    pr = X.XRRProblem(2, d["q"], d["y"], d["s"], device="cpu", dtype=dt, sld_param="gap")
    z = torch.zeros(6, pr.NS, dtype=dt)
    z[:, 2] = torch.tensor([math.log(9.0)] * 3 + [-40.0] * 3, dtype=dt)  # rho_1 = 15 or ~6
    z[:, 3] = torch.tensor([40.0, -40.0, 0.0] * 2, dtype=dt)
    u = pr.z_to_u(z)
    rho = 6 + 10 * u[:, 2:4]
    assert ((rho >= 6) & (rho <= 16)).all(), rho
    assert ((rho[:, 1] - rho[:, 0]).abs() >= X.P.D_RHO_MIN - 1e-9).all(), rho
    # extreme logits on every coordinate: always inside the support
    g = torch.Generator().manual_seed(9)
    zz = (torch.rand(5000, pr.NS, generator=g, dtype=F64) * 2 - 1).to(dt) * 60
    rr = 6 + 10 * pr.z_to_u(zz)[:, 2:4]
    assert ((rr >= 6) & (rr <= 16)).all() and ((rr[:, 1] - rr[:, 0]).abs() >= X.P.D_RHO_MIN - 1e-9).all()


def test_de_mixture_equals_torchemcee_move_mixture():
    """E = 1: DE mixture (gamma0 = 1 with probability 0.1, else 2.38/sqrt(2D)) is bitwise equal
    to torchemcee run_mcmc with moves ((DEMove(), 0.9), (DEMove(g0=1.0), 0.1)); the move choice
    is drawn with numpy exactly as run_mcmc does."""
    from panpe.likelihood_refinement.mcmc.torchemcee import DEMove, run_mcmc
    import ensemble as EN
    D, W, steps = 3, 16, 40
    A = torch.tensor([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]], dtype=F64)
    prec = torch.linalg.inv(A)

    def lp(x, group=None):
        return -0.5 * ((x @ prec) * x).sum(-1)
    x0 = torch.randn(W, D, generator=torch.Generator().manual_seed(3), dtype=F64)
    moves = (DEMove(), DEMove(g0=1.0))
    torch.manual_seed(77)
    np.random.seed(5)
    backend, _ = run_mcmc(x0.clone(), lp, steps, moves=((moves[0], 0.9), (moves[1], 0.1)), disable_tqdm=True)
    ref_chain = backend.get_chain()
    torch.manual_seed(77)
    np.random.seed(5)
    coords, logp = x0.clone()[None], lp(x0)[None]
    mine, jumps = [], 0
    for _ in range(steps):
        mv = np.random.choice(moves, p=np.array([0.9, 0.1]))
        jump = mv is moves[1]
        jumps += jump
        coords, logp, _, _ = EN.de_step(coords, logp, lp, EN.draw_de_like_torchemcee(W, "cpu", F64, jump=jump))
        mine.append(coords[0].clone())
    assert jumps > 0
    assert torch.equal(ref_chain, torch.stack(mine))
