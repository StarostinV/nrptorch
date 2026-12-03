"""Stan / posteriordb adapter (skipped unless bridgestan, posteriordb and a database are available:
set NRPTORCH_POSTERIORDB=<posteriordb>/posterior_database)."""

import math
import os

import numpy as np
import pytest
import torch

bs = pytest.importorskip("bridgestan")
pytest.importorskip("posteriordb")
PDB = os.environ.get("NRPTORCH_POSTERIORDB")
pytestmark = pytest.mark.skipif(PDB is None or not os.path.isdir(PDB), reason="set NRPTORCH_POSTERIORDB")

from nrptorch import MultivariateNormalReference, MALA, Untempered  # noqa: E402
from nrptorch.stan import StanDensity, from_posteriordb, stan_path  # noqa: E402

NAME = "eight_schools-eight_schools_noncentered"
F64 = torch.float64


@pytest.fixture(scope="module")
def eight():
    return from_posteriordb(NAME, PDB, n_threads=4)


def test_density_matches_bridgestan_and_threads_are_exact(eight):
    dens, _ = eight
    x = torch.randn(64, dens.dim, generator=torch.Generator().manual_seed(0), dtype=F64)
    lp = dens(x)
    ref = torch.tensor([dens.model.log_density(r.numpy(), propto=False, jacobian=True) for r in x], dtype=F64)
    assert torch.equal(lp, ref)
    serial = StanDensity(dens.model, n_threads=1)
    assert torch.equal(serial(x), lp)
    x32 = x.float()
    torch.testing.assert_close(dens(x32), lp.float())  # other dtypes: computed in float64, cast back


def test_gradient_matches_bridgestan_and_finite_differences(eight):
    dens, _ = eight
    x = torch.randn(8, dens.dim, generator=torch.Generator().manual_seed(1), dtype=F64).requires_grad_(True)
    g, = torch.autograd.grad(dens(x).sum(), x)
    for i in range(8):
        _, gb = dens.model.log_density_gradient(x[i].detach().numpy(), propto=False, jacobian=True)
        assert np.array_equal(g[i].numpy(), gb)
    h = 1e-6
    x0 = x[0].detach()
    fd = torch.stack([(dens((x0 + h * e)[None]) - dens((x0 - h * e)[None]))[0] / (2 * h) for e in torch.eye(dens.dim, dtype=F64)])
    torch.testing.assert_close(g[0], fd, rtol=1e-5, atol=1e-6)


def test_threaded_gradients_survive_stan_errors(eight):
    """Regression: a default (non-STAN_THREADS) build segfaulted here; the posteriordb loader
    compiles with STAN_THREADS, and the density refuses threaded gradients without it."""
    dens, _ = eight
    assert dens.threaded_gradients and dens.n_threads > 1
    g0 = torch.Generator().manual_seed(0)
    for _ in range(20):
        x = torch.randn(256, dens.dim, generator=g0, dtype=F64) * 10.0 ** torch.randint(0, 4, (256, 1), generator=g0)
        x.requires_grad_(True)
        lp = dens(x)
        g, = torch.autograd.grad(lp.sum(), x)
        assert torch.isfinite(g).all() and torch.isinf(lp).any()


def test_default_build_evaluates_gradients_serially(eight):
    dens, _ = eight
    default = bs.StanModel(_default_lib(), _data())
    d2 = StanDensity(default, n_threads=4)
    assert not d2.threaded_gradients
    x = torch.randn(64, d2.dim, generator=torch.Generator().manual_seed(4), dtype=F64).requires_grad_(True)
    g, = torch.autograd.grad(d2(x).sum(), x)
    g_ref, = torch.autograd.grad(dens(x).sum(), x)
    assert torch.equal(g, g_ref)


def _default_lib():
    from posteriordb import PosteriorDatabase
    return PosteriorDatabase(PDB).posterior(NAME).model.stan_code_file_path()


def _data():
    import json
    from posteriordb import PosteriorDatabase
    return json.dumps(PosteriorDatabase(PDB).posterior(NAME).data.values())


def test_nonfinite_points_become_minus_inf_not_errors(eight):
    dens, _ = eight
    x = torch.full((3, dens.dim), 1e300, dtype=F64)
    x[1] = float("nan")
    lp = dens(x)
    assert lp.shape == (3,) and not torch.isnan(lp).any()
    xg = x.clone().requires_grad_(True)
    g, = torch.autograd.grad(dens(xg).sum(), xg)
    assert torch.isfinite(g).all()


def test_reference_covers_transformed_parameters(eight):
    """eight_schools_noncentered samples theta_trans; the reference covers theta (a transformed
    parameter), mu and tau, so no unconstrained reference exists and comparison goes through
    to_names()."""
    dens, ref = eight
    assert ref is not None and "theta[1]" in ref["names"] and "mu" in ref["names"]
    assert ref["unconstrained"] is None
    u = torch.randn(5, dens.dim, generator=torch.Generator().manual_seed(2), dtype=F64)
    vals = dens.to_names(u, ref["names"])
    full = dens.constrain(u, include_tp=True)
    names = dens.param_names(include_tp=True)
    for j, n in enumerate(ref["names"]):
        np.testing.assert_array_equal(vals[:, j], full[:, names.index(n)])
    with pytest.raises(KeyError):
        dens.to_names(u, ["not_a_parameter"])


def test_unconstrain_constrain_roundtrip(eight):
    dens, _ = eight
    u = torch.randn(50, dens.dim, generator=torch.Generator().manual_seed(3), dtype=F64)
    torch.testing.assert_close(dens.unconstrain(dens.constrain(u)), u, rtol=1e-10, atol=1e-10)


def test_multivariate_normal_reference():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(3, 3, generator=g, dtype=F64)
    cov = A @ A.T + 0.5 * torch.eye(3, dtype=F64)
    loc = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
    q = MultivariateNormalReference(loc, cov)
    x = torch.randn(50, 3, generator=g, dtype=F64)
    torch.testing.assert_close(q.log_prob(x), torch.distributions.MultivariateNormal(loc, cov).log_prob(x))
    s = q.sample(200000, generator=torch.Generator().manual_seed(1), device="cpu", dtype=F64)
    torch.testing.assert_close(s.mean(0), loc, atol=0.02, rtol=0)
    torch.testing.assert_close(torch.cov(s.T), cov, atol=0.05, rtol=0.02)


@pytest.mark.parametrize("explorer", ["mala", "rwm"])
def test_target_is_the_reference_posterior(explorer):
    """Adapter correctness: chains started at exact posteriordb reference draws (mapped to the
    unconstrained space) stay distributed as the reference after many sweeps. arK has a
    positive-constrained sigma, so the change-of-variables Jacobian matters."""
    from nrptorch import RandomWalkMH
    dens, ref = from_posteriordb("arK-arK", PDB, n_threads=4)
    u = ref["unconstrained"].reshape(-1, dens.dim)
    C = 4096
    x0 = u[torch.randperm(u.shape[0], generator=torch.Generator().manual_seed(0))[:C]]
    q = MultivariateNormalReference(torch.zeros(dens.dim, dtype=F64), torch.eye(dens.dim, dtype=F64))
    ex = MALA(0.2) if explorer == "mala" else RandomWalkMH(0.3)  # acceptance ~0.6 / ~0.35 here
    sampler = Untempered(stan_path(dens, q), ex, n_chains=C, dtype=F64, seed=1)
    st = sampler.initialize(x0)
    st = st.replace(precond_diag=u.var(0)[None].clone())  # proposals scaled to the posterior
    for _ in range(100):
        st = sampler.sweep(st)
    acc = st.diagnostics.local_accepts.sum().item() / st.diagnostics.local_attempts.sum().item()
    assert acc > 0.2
    dr = dens.to_names(st.x, ref["names"])
    th = ref["draws"].reshape(-1, len(ref["names"]))
    z_mean = np.abs(dr.mean(0) - th.mean(0)) / (th.std(0) * np.sqrt(1 / C + 1 / th.shape[0]))
    sd_ratio = dr.std(0) / th.std(0)
    assert z_mean.max() < 5, z_mean
    assert np.abs(sd_ratio - 1).max() < 0.08, sd_ratio


@pytest.mark.parametrize("explorer", ["mala", "rwm"])
def test_eight_schools_exact_start_is_stationary(eight, explorer):
    """Same check where the change-of-variables Jacobian matters: tau > 0 has a wide posterior
    (log tau sd ~ 1). The reference covers theta (transformed), mu and tau; the sampled
    parameters are recovered as theta_trans = (theta - mu) / tau."""
    from nrptorch import RandomWalkMH
    dens, ref = eight
    names = ref["names"]
    th = ref["draws"].reshape(-1, len(names))
    col = {n: i for i, n in enumerate(names)}
    theta = th[:, [col[f"theta[{j}]"] for j in range(1, 9)]]
    mu, tau = th[:, col["mu"]], th[:, col["tau"]]
    params = np.concatenate([(theta - mu[:, None]) / tau[:, None], mu[:, None], tau[:, None]], 1)
    assert dens.param_names()[-2:] == ["mu", "tau"]
    u = dens.unconstrain(params)
    C = 4096
    x0 = u[torch.randperm(u.shape[0], generator=torch.Generator().manual_seed(0))[:C]]
    q = MultivariateNormalReference(torch.zeros(dens.dim, dtype=F64), torch.eye(dens.dim, dtype=F64))
    ex = MALA(0.3) if explorer == "mala" else RandomWalkMH(0.3)
    sampler = Untempered(stan_path(dens, q), ex, n_chains=C, dtype=F64, seed=1)
    st = sampler.initialize(x0)
    for _ in range(200):
        st = sampler.sweep(st)
    acc = st.diagnostics.local_accepts.sum().item() / st.diagnostics.local_attempts.sum().item()
    assert acc > 0.2
    dr = dens.to_names(st.x, names)
    z_mean = np.abs(dr.mean(0) - th.mean(0)) / (th.std(0) * np.sqrt(1 / C + 1 / th.shape[0]))
    sd_ratio = dr.std(0) / th.std(0)
    assert z_mean.max() < 5, z_mean
    assert np.abs(sd_ratio - 1).max() < 0.1, sd_ratio
