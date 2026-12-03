"""Gradient explorers (docs/EXPLORERS_DESIGN.md section 7)."""
import math

import numpy as np
import pytest
import torch

from nrptorch import HMC, MALA, NRPT, DiagNormalReference, GeometricPath, RandomWalkMH
from nrptorch.explorers import _ell_and_grad, hmc_kernel, leapfrog, mala_kernel

F64 = torch.float64


class Banana:
    """Non-Gaussian target with an analytic gradient (used by the scalar reference)."""
    b = 0.3

    def log_p(self, x):
        return -0.5 * x[:, 0] ** 2 / 4 - 0.5 * (x[:, 1] - self.b * x[:, 0] ** 2) ** 2

    def grad_np(self, x):
        d = x[1] - self.b * x[0] ** 2
        return np.array([-x[0] / 4 + d * 2 * self.b * x[0], -d])

    def log_p_np(self, x):
        return -0.5 * x[0] ** 2 / 4 - 0.5 * (x[1] - self.b * x[0] ** 2) ** 2


def banana_path():
    ref = DiagNormalReference(torch.zeros(2, dtype=F64), torch.full((2,), 3.0, dtype=F64))
    return GeometricPath(ref.log_prob, ref.sample, log_target=Banana().log_p), ref


def scalar_mala_log_r(x, y, beta, eps, M, ref_sd=3.0):
    """Independent numpy MALA log ratio on the tempered banana path."""
    bn = Banana()

    def ell(v):
        lq = -0.5 * ((v / ref_sd) ** 2).sum() - 2 * math.log(ref_sd) - math.log(2 * math.pi)
        return lq + beta * (bn.log_p_np(v) - lq)

    def grad(v):
        gq = -v / ref_sd ** 2
        return gq + beta * (bn.grad_np(v) - gq)

    def logq(to, frm):
        m = frm + 0.5 * eps ** 2 * M * grad(frm)
        return -0.5 * (((to - m) ** 2) / (eps ** 2 * M)).sum()
    return ell(y) - ell(x) + logq(x, y) - logq(y, x)


def test_mala_hastings_ratio_matches_scalar_reference():
    path, _ = banana_path()
    g = torch.Generator().manual_seed(0)
    N = 200
    x = torch.randn(N, 2, generator=g, dtype=F64) * 2
    z = torch.randn(N, 2, generator=g, dtype=F64)
    beta = torch.rand(N, generator=g, dtype=F64)
    eps = 0.2 + torch.rand(N, generator=g, dtype=F64)
    M = 0.5 + torch.rand(N, 2, generator=g, dtype=F64)
    lq, sc = path.components(x)
    _, _, _, gx, _ = _ell_and_grad(path, x, beta)
    y = x + 0.5 * eps[:, None] ** 2 * M * gx + eps[:, None] * M.sqrt() * z
    ref = torch.tensor([scalar_mala_log_r(x[i].numpy(), y[i].numpy(), float(beta[i]), float(eps[i]),
                                          M[i].numpy()) for i in range(N)], dtype=F64)
    # accept exactly when log u < min(0, log r): pin log r to 1e-9 from both sides
    for shift, expect in ((-1e-9, torch.ones(N, dtype=torch.bool)), (1e-9, ref.clamp(max=0) > 0)):
        log_u = ref.clamp(max=0) + shift
        out = mala_kernel(path, x, lq, sc, beta, eps, M, z, log_u)
        assert torch.equal(out[3], expect | (ref.clamp(max=0) + shift < ref.clamp(max=0)))
        torch.testing.assert_close(out[0][out[3]], y[out[3]])


def test_leapfrog_is_reversible_and_second_order():
    path, _ = banana_path()
    g = torch.Generator().manual_seed(1)
    N = 64
    x = torch.randn(N, 2, generator=g, dtype=F64)
    p = torch.randn(N, 2, generator=g, dtype=F64)
    beta = torch.full((N,), 0.7, dtype=F64)
    M = 0.5 + torch.rand(N, 2, generator=g, dtype=F64)
    eps = torch.full((N,), 0.05, dtype=F64)
    _, _, ell0, g0, _ = _ell_and_grad(path, x, beta)
    y, q, _, _, ell1, ok = leapfrog(path, x, p, g0, eps, M, 20, beta)
    _, _, _, g1, _ = _ell_and_grad(path, y, beta)
    x2, p2, _, _, _, _ = leapfrog(path, y, -q, g1, eps, M, 20, beta)
    torch.testing.assert_close(x2, x, rtol=0, atol=1e-10)
    torch.testing.assert_close(-p2, p, rtol=0, atol=1e-10)

    def dh(e):
        epsv = torch.full((N,), e, dtype=F64)
        y, q, _, _, ell1, _ = leapfrog(path, x, p, g0, epsv, M, int(round(1.0 / e)), beta)
        h0 = -ell0 + 0.5 * (M * p * p).sum(-1)
        h1 = -ell1 + 0.5 * (M * q * q).sum(-1)
        return (h1 - h0).abs().max()
    r = float(dh(0.02) / dh(0.01))  # fixed trajectory time 1: global energy error ~ eps^2
    assert 3.0 < r < 5.0, r


@pytest.mark.parametrize("make", [lambda: MALA(0.4), lambda: HMC(0.2, n_leapfrog=5)])
def test_untempered_correlated_gaussian_moments(make):
    """Kernel applied at beta = 1 to a correlated Gaussian target: analytic moments."""
    C = torch.tensor([[1.0, 0.8], [0.8, 1.0]], dtype=F64)
    P = torch.linalg.inv(C)
    ref = DiagNormalReference(torch.zeros(2, dtype=F64), torch.full((2,), 2.0, dtype=F64))
    path = GeometricPath(ref.log_prob, ref.sample, log_target=lambda x: -0.5 * ((x @ P) * x).sum(-1))
    ex = make()
    g = torch.Generator().manual_seed(2)
    N = 4000
    x = torch.randn(N, 2, generator=g, dtype=F64) @ torch.linalg.cholesky(C).T
    lq, sc = path.components(x)
    one = torch.ones(N, dtype=F64)
    step = torch.full((N,), float(ex.step_size), dtype=F64)
    M = torch.ones(N, 2, dtype=F64)
    acc = []
    for _ in range(60):
        x, lq, sc, a, bad = ex.kernel(path, x, lq, sc, one, step, M, ex.draw(N, 2, g, "cpu", F64))
        acc.append(float(a.double().mean()))
        assert not bad.any()
    cov = torch.cov(x.T)
    zc = (cov - C) / torch.sqrt((C.diagonal()[:, None] * C.diagonal()[None] + C ** 2) / N)
    zm = x.mean(0) / torch.sqrt(C.diagonal() / N)
    assert zc.abs().max() < 4.5 and zm.abs().max() < 4.5, (zc, zm)
    assert 0.3 < np.mean(acc) < 0.99


@pytest.mark.parametrize("make", [lambda: MALA(0.5), lambda: HMC(0.25, n_leapfrog=4)])
def test_product_law_preserved_with_gradient_explorers(make):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import GaussianModel
    gauss = GaussianModel(D=2, sigma=0.5)
    B, K = 30000, 5
    s = NRPT(gauss.path(), make(), n_temperatures=K, n_ladders=B, dtype=F64, seed=13)
    x0 = gauss.exact_draws(s.betas, B, torch.Generator().manual_seed(8))
    st = s.initialize(x0)
    for _ in range(4):
        st = s.sweep(st)
    D = gauss.D
    mus, vs = zip(*(gauss.tempered_moments(float(b)) for b in s.betas))
    mu, sig = torch.cat(mus), torch.diag(torch.cat(vs))
    flat = st.x.reshape(B, K * D)
    zm = (flat.mean(0) - mu) / (sig.diagonal() / B).sqrt()
    c = flat - mu
    cov = c.T @ c / B
    sd = ((torch.outer(sig.diagonal(), sig.diagonal()) + sig ** 2) / B).sqrt()
    zmax = max(float(zm.abs().max()), float(((cov - sig) / sd).triu().abs().max()))
    assert zmax < 5.0, zmax
    acc = st.diagnostics.local_accepts[1:].double() / st.diagnostics.local_attempts[1:]
    assert (acc > 0.2).all() and (acc < 1.0).all(), acc  # the kernel actually moves


@pytest.mark.parametrize("make", [lambda: MALA(0.3), lambda: HMC(0.2, n_leapfrog=3)])
def test_gradient_explorers_keep_no_graph_and_adapt(make):
    w = torch.tensor(1.0, dtype=F64, requires_grad=True)
    ref = DiagNormalReference(torch.zeros(3, dtype=F64), torch.ones(3, dtype=F64))
    path = GeometricPath(ref.log_prob, ref.sample, log_likelihood=lambda x: -w * ((x - 1) ** 2).sum(-1))
    ex = make()
    s = NRPT(path, ex, n_temperatures=6, n_ladders=16, dtype=F64, seed=1)
    st, _ = s.warmup(s.initialize(), 600, adapt_schedule=True, adapt_local=True)
    res = s.sample(st, 200)
    for t in (res.samples, res.state.x, res.state.score, res.state.step_size):
        assert not t.requires_grad and t.grad_fn is None
    acc = res.diagnostics["local_accept_rate"][1:]
    assert (acc - ex.target_accept).abs().max() < 0.12, acc
    assert res.diagnostics["nonfinite_local"] == 0


def test_grouped_gradient_explorer_uses_each_groups_target():
    from test_groups import GroupedGaussian
    G, Bg, K = 3, 8000, 4
    m = GroupedGaussian(G, D=2, seed=4)
    s = NRPT(m.path(), MALA(0.4), n_temperatures=K, n_ladders=G * Bg, n_groups=G, dtype=F64, seed=2)
    betas = torch.linspace(0, 1, K, dtype=F64).expand(G, K).clone()
    st = s.initialize(m.exact(betas, Bg, torch.Generator().manual_seed(3)))
    for _ in range(4):
        st = s.sweep(st)
    x = st.x.view(G, Bg, K, 2)
    for gi in range(G):
        mu, v = m.moments(gi, 1.0)
        z = (x[gi, :, -1].mean(0) - mu) / (v / Bg).sqrt()
        assert z.abs().max() < 4.5, (gi, z)


# --------------------------------------------------- non-unit preconditioners (codex review)
def scalar_hmc(x, p0, beta, eps, M, n, ref_sd=3.0):
    """Independent numpy HMC on the tempered banana path: returns (y, -dH)."""
    bn = Banana()

    def ell(v):
        lq = -0.5 * ((v / ref_sd) ** 2).sum()
        return lq + beta * (bn.log_p_np(v) - lq)

    def grad(v):
        gq = -v / ref_sd ** 2
        return gq + beta * (bn.grad_np(v) - gq)
    p = p0 / np.sqrt(M)  # momentum ~ N(0, M^{-1})
    h0 = -ell(x) + 0.5 * (M * p * p).sum()
    y = x.copy()
    p = p + 0.5 * eps * grad(y)
    for i in range(n):
        y = y + eps * M * p
        if i < n - 1:
            p = p + eps * grad(y)
    p = p + 0.5 * eps * grad(y)
    h1 = -ell(y) + 0.5 * (M * p * p).sum()
    return y, -(h1 - h0)


def test_hmc_matches_scalar_reference_with_unequal_mass():
    path, _ = banana_path()
    g = torch.Generator().manual_seed(4)
    N, n = 100, 6
    x = torch.randn(N, 2, generator=g, dtype=F64) * 2
    p0 = torch.randn(N, 2, generator=g, dtype=F64)
    beta = torch.rand(N, generator=g, dtype=F64)
    eps = 0.05 + 0.2 * torch.rand(N, generator=g, dtype=F64)
    M = torch.stack([0.3 + torch.rand(N, generator=g, dtype=F64), 2.0 + 3 * torch.rand(N, generator=g, dtype=F64)], 1)
    lq, sc = path.components(x)
    ref = [scalar_hmc(x[i].numpy(), p0[i].numpy(), float(beta[i]), float(eps[i]), M[i].numpy(), n) for i in range(N)]
    y_ref = torch.tensor(np.stack([r[0] for r in ref]), dtype=F64)
    lr = torch.tensor([r[1] for r in ref], dtype=F64)
    out = hmc_kernel(path, x, lq, sc, beta, eps, M, p0, lr.clamp(max=0) - 1e-9, n)
    assert out[3].all()
    torch.testing.assert_close(out[0], y_ref, rtol=0, atol=1e-12)
    out = hmc_kernel(path, x, lq, sc, beta, eps, M, p0, lr.clamp(max=0) + 1e-9, n)
    assert not out[3].any()


@pytest.mark.parametrize("make", [lambda: MALA(0.4), lambda: HMC(0.25, n_leapfrog=4)])
def test_product_law_with_unequal_preconditioner_and_mixed_moments(make):
    """Non-unit, unequal diagonal preconditioner per slot; means, covariance and mixed
    fourth moments of the product law (catches mass/kinetic convention errors)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import GaussianModel
    gauss = GaussianModel(D=2, sigma=0.5)
    B, K = 30000, 4
    s = NRPT(gauss.path(), make(), n_temperatures=K, n_ladders=B, dtype=F64, seed=17)
    st = s.initialize(gauss.exact_draws(s.betas, B, torch.Generator().manual_seed(6)))
    pre = torch.tensor([[1.0, 1.0], [0.15, 3.0], [4.0, 0.2], [0.3, 0.05]], dtype=F64)
    st = st.replace(precond_diag=pre, step_size=st.step_size * 0.6)
    for _ in range(6):
        st = s.sweep(st)
    D = gauss.D
    mus, vs = zip(*(gauss.tempered_moments(float(b)) for b in s.betas))
    mu, var = torch.cat(mus), torch.cat(vs)
    flat = st.x.reshape(B, K * D)
    zz = (flat - mu) / var.sqrt()
    zm = zz.mean(0) * math.sqrt(B)
    zv = ((zz ** 2).mean(0) - 1) / math.sqrt(2 / B)
    m22 = (zz ** 2).T @ (zz ** 2) / B
    off = ~torch.eye(K * D, dtype=torch.bool)
    z22 = (m22[off] - 1) / math.sqrt(8 / B)
    zmax = max(float(zm.abs().max()), float(zv.abs().max()), float(z22.abs().max()))
    assert zmax < 5.0, zmax
    acc = st.diagnostics.local_accepts[1:].double() / st.diagnostics.local_attempts[1:]
    assert (acc > 0.2).all() and (acc < 1.0).all(), acc  # the kernel actually moves


def test_hmc_checkpoint_validates_trajectory_settings():
    path, _ = banana_path()
    a = NRPT(path, HMC(0.2, n_leapfrog=7, jitter=True), n_temperatures=3, n_ladders=2, dtype=F64)
    ck = a.checkpoint(a.initialize())
    for other in (HMC(0.2, n_leapfrog=2, jitter=True), HMC(0.2, n_leapfrog=7, jitter=False)):
        b = NRPT(path, other, n_temperatures=3, n_ladders=2, dtype=F64)
        with pytest.raises(ValueError):
            b.restore(ck)
    c = NRPT(path, HMC(0.2, n_leapfrog=7, jitter=True), n_temperatures=3, n_ladders=2, dtype=F64)
    c.restore(ck)


def test_mala_reports_invalid_current_gradient():
    ref = DiagNormalReference(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64))
    path = GeometricPath(ref.log_prob, ref.sample, log_target=lambda x: -torch.sqrt(x[:, 0].abs()))
    x = torch.zeros(4, 1, dtype=F64)  # finite density, NaN gradient
    lq, sc = path.components(x)
    one = torch.ones(4, dtype=F64)
    # log u = -inf would accept any finite ratio: the invalid gradient must still block it
    out = mala_kernel(path, x, lq, sc, one, one * 0.5, torch.ones(4, 1, dtype=F64),
                      torch.randn(4, 1, dtype=F64), torch.full((4,), float("-inf"), dtype=F64))
    assert out[4].all() and not out[3].any()


def test_grad_chunking_is_exact():
    path, _ = banana_path()
    g = torch.Generator().manual_seed(11)
    x = torch.randn(1000, 2, generator=g, dtype=F64)
    beta = torch.rand(1000, generator=g, dtype=F64)
    full = _ell_and_grad(path, x, beta)
    path.grad_chunk = 37
    chunked = _ell_and_grad(path, x, beta)
    for a, b in zip(full, chunked):
        assert torch.equal(a, b)
