"""Pyro integration (docs/PYRO_DESIGN.md section 6). Skipped without pyro-ppl."""

import math

import pytest
import torch

pyro = pytest.importorskip("pyro")
import pyro.distributions as dist  # noqa: E402
import pyro.poutine as poutine  # noqa: E402
from scipy import stats  # noqa: E402

from nrptorch.pyro import NRPTPyro, PyroModelError, PyroModelPath  # noqa: E402

F64 = torch.float64


@pytest.fixture(autouse=True)
def _clear_param_store():
    pyro.clear_param_store()
    yield


def normal_model(y):
    mu = pyro.sample("mu", dist.Normal(torch.tensor(0.0, dtype=F64), 2.0))
    pyro.sample("sigma", dist.HalfNormal(torch.tensor(1.0, dtype=F64)))  # prior only
    with pyro.plate("data", len(y)):
        pyro.sample("obs", dist.Normal(mu, 0.5), obs=y)


Y = torch.tensor([1.2, 0.7, 2.1, 1.5, 0.9], dtype=F64)


def _conjugate():
    n = len(Y)
    pv = 1 / (1 / 4 + n / 0.25)
    return pv * float(Y.sum()) / 0.25, math.sqrt(pv)


@pytest.mark.parametrize("explorer", ["rwm", "mala"])
def test_conjugate_posterior(explorer):
    """Analytic posterior of mu; sigma keeps its HalfNormal(1) prior (not in the likelihood)."""
    s = NRPTPyro(normal_model, (Y,), n_temperatures=8, n_ladders=8, explorer=explorer, seed=1)
    r = s.run(warmup=512, n_sweeps=3000)
    m, sd = _conjugate()
    mu = r.samples["mu"]
    ess = r.site_summary["mu"]["ess_bulk"]
    assert abs(float(mu.mean()) - m) < 5 * sd / math.sqrt(ess)
    assert abs(float(mu.std()) - sd) < 5 * sd / math.sqrt(2 * ess) + 0.01 * sd
    sig = r.samples["sigma"]
    ess_s = r.site_summary["sigma"]["ess_bulk"]
    true_m, true_sd = math.sqrt(2 / math.pi), math.sqrt(1 - 2 / math.pi)
    assert abs(float(sig.mean()) - true_m) < 5 * true_sd / math.sqrt(ess_s)
    assert max(v["rhat"] for v in r.site_summary.values()) < 1.01
    assert r.samples["mu"].shape == (3000, 8) and r.samples["sigma"].shape == (3000, 8)


def constrained_model():
    pyro.sample("scale", dist.HalfNormal(torch.tensor(1.5, dtype=F64)))
    pyro.sample("w", dist.Dirichlet(torch.tensor([2.0, 3.0, 4.0], dtype=F64)))
    pyro.sample("p", dist.Beta(torch.tensor(2.0, dtype=F64), 5.0))


def _numeric_log_prior(u):
    """Independent check: constrained log densities + log|det J| by autograd on each site's
    map from its unconstrained coordinates (simplex: the first K-1 coordinates)."""
    from torch.distributions import biject_to
    total = 0.0
    specs = [("scale", dist.HalfNormal(torch.tensor(1.5, dtype=F64)), slice(0, 1), None),
             ("w", dist.Dirichlet(torch.tensor([2.0, 3.0, 4.0], dtype=F64)), slice(1, 3), 2),
             ("p", dist.Beta(torch.tensor(2.0, dtype=F64), 5.0), slice(3, 4), None)]
    for _, d, sl, keep in specs:
        t = biject_to(d.support)
        us = u[sl].clone()
        shape = () if keep is None else (keep,)
        f = (lambda v: t(v.reshape(shape)).reshape(-1)[:1]) if keep is None else (lambda v: t(v)[:keep])
        J = torch.autograd.functional.jacobian(f, us)
        total += float(d.log_prob(t(us.reshape(shape) if keep is None else us)))
        total += float(torch.linalg.slogdet(J.reshape(len(us), len(us)))[1])
    return total


def test_log_prior_matches_numeric_jacobian():
    mp = PyroModelPath(constrained_model)
    assert mp.D == 4 and mp.names == ["scale", "w", "p"]
    g = torch.Generator().manual_seed(0)
    u = mp.sample_prior(6, generator=g, device="cpu", dtype=F64)
    lp = mp.log_prior(u)
    for i in range(6):
        assert abs(float(lp[i]) - _numeric_log_prior(u[i])) < 1e-9
    assert torch.equal(mp.log_likelihood(u), torch.zeros(6, dtype=F64))


def test_prior_draws_follow_the_prior():
    mp = PyroModelPath(constrained_model)
    g = torch.Generator().manual_seed(3)
    z = mp.constrain(mp.sample_prior(20000, generator=g, device="cpu", dtype=F64))
    assert stats.kstest(z["scale"].numpy(), stats.halfnorm(scale=1.5).cdf).pvalue > 1e-3
    assert stats.kstest(z["p"].numpy(), stats.beta(2, 5).cdf).pvalue > 1e-3
    assert stats.kstest(z["w"][:, 0].numpy(), stats.beta(2, 7).cdf).pvalue > 1e-3  # Dirichlet marginal
    assert torch.allclose(z["w"].sum(-1), torch.ones(20000, dtype=F64))


def hier_model(y):
    tau = pyro.sample("tau", dist.HalfCauchy(torch.tensor(1.0, dtype=F64)))
    mu = pyro.sample("mu", dist.Normal(torch.tensor(0.0, dtype=F64), 5.0))
    with pyro.plate("groups", y.shape[0], dim=-2):
        theta = pyro.sample("theta", dist.Normal(mu, tau))
        with pyro.plate("obs_plate", y.shape[1], dim=-1):
            pyro.sample("obs", dist.Normal(theta, 1.0), obs=y)


def test_hierarchical_batched_equals_loop():
    y = torch.randn(3, 4, generator=torch.Generator().manual_seed(0), dtype=F64)
    mp = PyroModelPath(hier_model, (y,))  # construction runs check_vectorization
    assert mp.max_plate_nesting == 2 and mp.D == 5
    g = torch.Generator().manual_seed(1)
    u = mp.sample_prior(16, generator=g, device="cpu", dtype=F64)
    u = u + 0.3 * torch.randn(u.shape, generator=g, dtype=F64)  # off the prior draws too
    lp_b, ll_b = mp._batched(u)
    lp_l, ll_l = mp._looped(u)
    assert torch.allclose(lp_b, lp_l, rtol=1e-12, atol=1e-10)
    assert torch.allclose(ll_b, ll_l, rtol=1e-12, atol=1e-10)


def broken_model(y):
    x = pyro.sample("x", dist.Normal(torch.zeros(3, dtype=F64), 1.0).to_event(1))
    pyro.sample("obs", dist.Normal(x.sum(), 1.0), obs=y)  # bug: sums the particle dim too


def test_broadcasting_bug_is_rejected():
    with pytest.raises(PyroModelError, match="disagrees with the per-state loop"):
        PyroModelPath(broken_model, (torch.tensor(1.0, dtype=F64),))
    # the loop fallback is correct for any model
    mp = PyroModelPath(broken_model, (torch.tensor(1.0, dtype=F64),), vectorize=False)
    u = torch.zeros(2, 3, dtype=F64)
    assert torch.allclose(mp.log_likelihood(u), dist.Normal(0.0, 1.0).log_prob(torch.tensor(1.0)).double()
                          .expand(2))


def test_rng_contract():
    mp = PyroModelPath(constrained_model)
    torch.manual_seed(99)
    before = torch.get_rng_state()
    a = mp.sample_prior(5, generator=torch.Generator().manual_seed(7), device="cpu", dtype=F64)
    b = mp.sample_prior(5, generator=torch.Generator().manual_seed(7), device="cpu", dtype=F64)
    assert torch.equal(a, b)
    assert torch.equal(torch.get_rng_state(), before)
    c = mp.sample_prior(5, generator=torch.Generator().manual_seed(8), device="cpu", dtype=F64)
    assert not torch.equal(a, c)


def test_unsupported_models_raise():
    def discrete():
        pyro.sample("k", dist.Categorical(torch.ones(3) / 3))

    def subsampled(y):
        m = pyro.sample("m", dist.Normal(torch.tensor(0.0, dtype=F64), 1.0))
        with pyro.plate("d", 10, subsample_size=3) as idx:
            pyro.sample("obs", dist.Normal(m, 1.0), obs=y[idx])

    with pytest.raises(PyroModelError, match="discrete"):
        PyroModelPath(discrete)
    with pytest.raises(PyroModelError, match="subsampling"):
        PyroModelPath(subsampled, (torch.zeros(10, dtype=F64),))


# ---------------------------------------------------------------- review r1 regressions
def dependent_support_model():
    a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
    pyro.sample("z", dist.Uniform(torch.zeros_like(a), a))  # support depends on a latent


def test_dependent_support():
    """Prior draws are mapped with their own bounds (no clipping at the prototype's bound), and
    the log prior uses the per-state Jacobian: z/a ~ U(0,1) and log prior_U matches the hand
    computation log LN(a) + log a  +  log(1/a) + log(a s(1-s)), s = sigmoid(u_z)."""
    mp = PyroModelPath(dependent_support_model)
    g = torch.Generator().manual_seed(5)
    u = mp.sample_prior(20000, generator=g, device="cpu", dtype=F64)
    z = mp.constrain(u)
    r = (z["z"] / z["a"]).numpy()
    assert stats.kstest(r, "uniform").pvalue > 1e-3
    assert float(z["a"].max()) > 20 and float((z["z"] > z["a"]).double().mean()) == 0.0
    x = u[:7]
    a = x[:, 0].exp()
    s = torch.sigmoid(x[:, 1])
    hand = (dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0).log_prob(a) + x[:, 0]
            - a.log() + (a * s * (1 - s)).log())
    assert torch.allclose(mp.log_prior(x), hand, rtol=1e-12, atol=1e-12)


def test_scaled_or_masked_latents_rejected():
    def scaled():
        with poutine.scale(scale=2.0):
            pyro.sample("x", dist.Normal(torch.tensor(0.0, dtype=F64), 1.0))

    def masked():
        pyro.sample("x", dist.Normal(torch.tensor(0.0, dtype=F64), 1.0).mask(False))

    def imputed(y, m):
        mu = pyro.sample("mu", dist.Normal(torch.tensor(0.0, dtype=F64), 1.0))
        with pyro.plate("d", len(y)):
            pyro.sample("obs", dist.Normal(mu, 1.0), obs=y, obs_mask=m)

    def nested_masked():
        pyro.sample("x", dist.MaskedMixture(torch.tensor(True), dist.Normal(torch.tensor(0.0, dtype=F64), 1.0),
                                            dist.Normal(torch.tensor(2.0, dtype=F64), 1.0).mask(False)))

    def tilted_delta():
        x = pyro.sample("x", dist.Normal(torch.tensor(0.0, dtype=F64), 1.0))
        pyro.sample("z", dist.Delta(2 * x, log_density=x))

    def deep_masked():
        d = dist.Normal(torch.tensor(0.0, dtype=F64), 1.0).mask(False)
        for _ in range(30):
            d = dist.Independent(d, 0)
        pyro.sample("x", d)

    for f, args in ((scaled, ()), (masked, ()), (nested_masked, ()), (tilted_delta, ()), (deep_masked, ()),
                    (imputed, (torch.zeros(4, dtype=F64), torch.tensor([True, False, True, True])))):
        with pytest.raises(PyroModelError, match="scaled, masked or unnormalized"):
            PyroModelPath(f, args)


def test_constrain_single_state_and_float32():
    mp = PyroModelPath(constrained_model)
    one = mp.constrain(torch.zeros(4, dtype=F64))
    assert one["scale"].shape == () and one["w"].shape == (3,)
    y32 = Y.float()

    def model32(y):
        mu = pyro.sample("mu", dist.Normal(torch.tensor(0.0), 2.0))
        with pyro.plate("data", len(y)):
            pyro.sample("obs", dist.Normal(mu, 0.5), obs=y)
    s = NRPTPyro(model32, (y32,), n_temperatures=4, n_ladders=4, dtype=torch.float32, seed=0)
    r = s.run(warmup=128, n_sweeps=256)
    assert r.samples["mu"].dtype == torch.float32 and torch.isfinite(r.samples["mu"]).all()


def test_cache_respects_grad_mode():
    mp = PyroModelPath(normal_model, (Y,))
    u = torch.zeros(3, 2, dtype=F64, requires_grad=True)
    with torch.no_grad():
        lp0 = mp.log_prior(u)
    assert lp0.grad_fn is None
    lp1 = mp.log_prior(u)  # same tensor, grad enabled now: must be recomputed with a graph
    assert lp1.grad_fn is not None
    assert mp.log_likelihood(u) is mp._cache[3]  # second call of the pair hits the cache
    v = torch.zeros(3, 2, dtype=F64)
    assert mp.log_prior(v).grad_fn is None
    v.requires_grad_()
    assert mp.log_prior(v).grad_fn is not None  # requires_grad changed: recomputed


def test_hmc_explorer_runs():
    s = NRPTPyro(normal_model, (Y,), n_temperatures=4, n_ladders=4, explorer="hmc", n_leapfrog=4, seed=2)
    r = s.run(warmup=256, n_sweeps=512)
    m, sd = _conjugate()
    assert abs(float(r.samples["mu"].mean()) - m) < 0.1


def test_mixture_prior_latent():
    """A latent with a same-family mixture prior: support unwrapped to the components'; log prior
    equals the mixture density (real support, identity transform) and draws follow the prior."""
    def m():
        pyro.sample("x", dist.MixtureSameFamily(
            dist.Categorical(torch.tensor([0.3, 0.7], dtype=F64)),
            dist.Normal(torch.tensor([-2.0, 3.0], dtype=F64), torch.tensor([0.5, 1.0], dtype=F64))))
    mp = PyroModelPath(m)
    u = mp.sample_prior(20000, generator=torch.Generator().manual_seed(4), device="cpu", dtype=F64)
    ref = dist.MixtureSameFamily(dist.Categorical(torch.tensor([0.3, 0.7], dtype=F64)),
                                 dist.Normal(torch.tensor([-2.0, 3.0], dtype=F64),
                                             torch.tensor([0.5, 1.0], dtype=F64)))
    assert torch.allclose(mp.log_prior(u[:9]), ref.log_prob(u[:9, 0]), rtol=1e-12, atol=1e-12)
    assert abs(float((u[:, 0] < 0.5).double().mean()) - 0.3) < 0.015


def test_mixture_support_unwrapping_and_rejection():
    def to_event_mix():
        pyro.sample("x", dist.MixtureSameFamily(
            dist.Categorical(torch.full((3, 2), 0.5, dtype=F64)),
            dist.Normal(torch.zeros(3, 2, dtype=F64), 1.0)).to_event(1))

    def uniform_mix():
        pyro.sample("x", dist.MixtureSameFamily(
            dist.Categorical(torch.full((2,), 0.5, dtype=F64)),
            dist.Uniform(torch.zeros(2, dtype=F64), torch.ones(2, dtype=F64))))

    mp = PyroModelPath(to_event_mix)
    assert mp.D == 3
    with pytest.raises(PyroModelError, match="parameter-dependent"):
        PyroModelPath(uniform_mix)
    with pytest.raises(PyroModelError, match="parameter-dependent"):
        PyroModelPath(uniform_mix, vectorize=False)


def test_zero_likelihood_states_score_minus_inf():
    def m(y):
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        pyro.sample("y", dist.Uniform(torch.zeros_like(a), a), obs=y)
    y = torch.tensor(1.0, dtype=F64)
    for vec in (True, False):
        mp = PyroModelPath(m, (y,), vectorize=vec)
        u = torch.tensor([[-1.0], [0.5]], dtype=F64)  # a = e^-1 < 1 (y outside), a = e^0.5
        ll = mp.log_likelihood(u)
        assert ll[0] == float("-inf") and abs(float(ll[1]) - (-0.5)) < 1e-12

    def pareto(y):  # support y >= a; without validation Pareto.log_prob is finite below a
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        pyro.sample("y", dist.Pareto(a, 2.0), obs=y)
    for vec in (True, False):
        mp = PyroModelPath(pareto, (y,), vectorize=vec)
        ll = mp.log_likelihood(torch.tensor([[0.5], [-0.5]], dtype=F64))  # a = e^0.5 > y: zero
        assert ll[0] == float("-inf") and torch.isfinite(ll[1])


def test_invalid_parameters_and_masks_per_state():
    """Review r5 cases: an invalid parameter computed from a latent scores -inf; a site mask of
    Python True keeps the support check; a distribution mask exempts the masked observation."""
    y = torch.tensor(1.0, dtype=F64)

    def weibull(y):
        x = pyro.sample("x", dist.Normal(torch.tensor(1.0, dtype=F64), 1.0))
        pyro.sample("y", dist.Weibull(x, 1.0), obs=y)  # scale must be > 0

    def pareto_masked_true(y):
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        with poutine.mask(mask=True):
            pyro.sample("y", dist.Pareto(a, 2.0), obs=y)

    def pareto_dist_mask_false(y):
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        pyro.sample("y", dist.Pareto(a, 2.0).mask(False), obs=y)

    for vec in (True, False):
        ll = PyroModelPath(weibull, (y,), vectorize=vec).log_likelihood(
            torch.tensor([[-1.0], [2.0]], dtype=F64))
        assert ll[0] == float("-inf") and torch.isfinite(ll[1])
        ll = PyroModelPath(pareto_masked_true, (y,), vectorize=vec).log_likelihood(
            torch.tensor([[0.5]], dtype=F64))
        assert ll[0] == float("-inf")
        ll = PyroModelPath(pareto_dist_mask_false, (y,), vectorize=vec).log_likelihood(
            torch.tensor([[0.5]], dtype=F64))
        assert ll[0] == 0.0


def test_nested_bounded_mixture_rejected():
    def m():
        pyro.sample("x", dist.MixtureSameFamily(
            dist.Categorical(torch.full((2,), 0.5, dtype=F64)),
            dist.Uniform(torch.zeros(2, 3, dtype=F64), torch.ones(2, 3, dtype=F64)).to_event(1)))
    for vec in (True, False):
        with pytest.raises(PyroModelError, match="parameter-dependent"):
            PyroModelPath(m, vectorize=vec)


def test_bisection_isolates_invalid_states():
    """A batch mixing valid and zero-likelihood states: valid states get exactly their per-state
    values (batched speed kept), invalid ones log-likelihood -inf with a finite prior (the prior
    is valid there), and each invalid state is counted once."""
    y = torch.tensor(1.0, dtype=F64)

    def weibull(y):
        x = pyro.sample("x", dist.Normal(torch.tensor(1.0, dtype=F64), 1.0))
        pyro.sample("y", dist.Weibull(x, 1.0), obs=y)

    mp = PyroModelPath(weibull, (y,))
    u = torch.tensor([[0.5], [-1.0], [2.0], [-0.1], [1.5], [0.7], [-3.0], [0.2]], dtype=F64)
    n0 = mp.n_invalid_states
    lp, ll = mp._batched(u)
    assert mp.n_invalid_states - n0 == 3
    bad = u[:, 0] <= 0
    assert torch.isinf(ll[bad]).all() and torch.isfinite(ll[~bad]).all()
    prior = dist.Normal(torch.tensor(1.0, dtype=F64), 1.0).log_prob(u[:, 0])
    assert torch.allclose(lp, prior, rtol=1e-12, atol=1e-12)  # finite everywhere
    good = u[~bad, 0]
    want = dist.Weibull(good, 1.0).log_prob(y)
    assert torch.allclose(ll[~bad], want, rtol=1e-12, atol=1e-12)


def test_review_r7_fallbacks():
    """Geometric's differently worded validation error is isolated; a non-PD covariance in the
    unvalidated re-run does not crash; an all-invalid batch keeps gradients computable."""
    y0 = torch.tensor(0.0, dtype=F64)

    def geometric(y):
        x = pyro.sample("x", dist.Normal(torch.tensor(1.0, dtype=F64), 1.0))
        pyro.sample("y", dist.Geometric(probs=x.clamp(0, 1)), obs=y)

    def mvn(y):
        x = pyro.sample("x", dist.Normal(torch.tensor(1.0, dtype=F64), 1.0))
        cov = x[..., None, None] * torch.eye(2, dtype=F64)
        pyro.sample("y", dist.MultivariateNormal(torch.zeros(2, dtype=F64), covariance_matrix=cov), obs=y)

    for vec in (True, False):
        ll = PyroModelPath(geometric, (y0,), check=False, vectorize=vec).log_likelihood(
            torch.tensor([[0.0], [0.5]], dtype=F64))
        assert ll[0] == float("-inf") and torch.isfinite(ll[1])
        lp, ll = PyroModelPath(mvn, (torch.zeros(2, dtype=F64),), check=False, vectorize=vec).densities(
            torch.tensor([[-1.0], [2.0]], dtype=F64))
        assert ll[0] == float("-inf") and torch.isfinite(ll[1])

    def lognormal():
        pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
    from nrptorch.explorers import _ell_and_grad
    mp = PyroModelPath(lognormal)
    from nrptorch.paths import GeometricPath
    path = GeometricPath(mp.log_prior, mp.sample_prior, log_likelihood=mp.log_likelihood)
    out = _ell_and_grad(path, torch.tensor([[-1000.0]], dtype=F64), torch.tensor([1.0], dtype=F64))
    assert out is not None


def test_masked_observations_outside_support_are_ignored():
    """Review r8: a masked (held-out) observation outside its support must not truncate the
    posterior (Pyro's validation ignores masks); an unmasked one must."""
    def site_mask():
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        with poutine.mask(mask=False):
            pyro.sample("heldout", dist.Uniform(torch.zeros_like(a), a), obs=torch.tensor(1.0, dtype=F64))

    def tensor_mask(y, m):
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        with pyro.plate("d", 2):
            with poutine.mask(mask=m):
                pyro.sample("y", dist.Uniform(torch.zeros_like(a), a), obs=y)

    u = torch.tensor([[-1.0], [1.0]], dtype=F64)  # a = e^-1 < 1, a = e
    for vec in (True, False):
        ll = PyroModelPath(site_mask, vectorize=vec).log_likelihood(u)
        assert torch.equal(ll, torch.zeros(2, dtype=F64))
        y = torch.tensor([0.2, 1.0], dtype=F64)
        ll = PyroModelPath(tensor_mask, (y, torch.tensor([True, False])), vectorize=vec).log_likelihood(u)
        assert torch.allclose(ll, torch.tensor([1.0, -1.0], dtype=F64))  # only y=0.2 counts: -log a
        ll = PyroModelPath(tensor_mask, (y, torch.tensor([True, True])), vectorize=vec).log_likelihood(u)
        assert ll[0] == float("-inf") and torch.isfinite(ll[1])


def test_ensemble_explorer_and_evidence():
    """Explorers by name as in nrptorch.sample, including an ensemble move (ensemble units for
    R-hat); the run reports the model's log marginal likelihood (conjugate: analytic)."""
    s = NRPTPyro(normal_model, (Y,), n_temperatures=8, explorer="stretch", seed=0)
    r = s.run(warmup=512, n_sweeps=1500)
    assert r.unconstrained.shape[1] == 16  # W = max(2D, 4) = 4 walkers, 4 ensembles
    m, sd = _conjugate()
    assert abs(float(r.samples["mu"].mean()) - m) < 0.05
    # log p(y) = log N(Y; 0, 4 I + 0.25 I...) for mu ~ N(0, 4); sigma's prior integrates to 1
    n = len(Y)
    cov = 0.25 * torch.eye(n, dtype=F64) + 4.0 * torch.ones(n, n, dtype=F64)
    truth = float(torch.distributions.MultivariateNormal(torch.zeros(n, dtype=F64), cov).log_prob(Y))
    assert abs(r.log_evidence - truth) < 5 * r.evidence.mcse + 0.05


def test_distribution_mask_inside_independent():
    """Review r9: a masked element of an Independent (to_event) likelihood outside its support must
    not invalidate the event (exact: likelihood (1/a) 1{a > 0.2} for the unmasked y = 0.2)."""
    def model():
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        lik = dist.Uniform(torch.zeros(2, dtype=F64), a[..., None]).mask(torch.tensor([True, False])).to_event(1)
        pyro.sample("y", lik, obs=torch.tensor([0.2, 1.0], dtype=F64))
    for vec in (True, False):
        ll = PyroModelPath(model, vectorize=vec).log_likelihood(torch.tensor([[-1.0], [1.0], [-2.0]], dtype=F64))
        assert torch.allclose(ll[:2], torch.tensor([1.0, -1.0], dtype=F64)), ll  # a = e^-1 > 0.2, a = e
        assert ll[2] == float("-inf")  # a = e^-2 < 0.2: the unmasked observation is outside


def test_invalid_state_count_excludes_masked_only_states():
    """Review r10: states whose only validation failure is a masked observation are valid and
    are not counted as invalid."""
    def model():
        a = pyro.sample("a", dist.LogNormal(torch.tensor(0.0, dtype=F64), 1.0))
        with poutine.mask(mask=False):
            pyro.sample("y", dist.Uniform(torch.zeros_like(a), a), obs=torch.tensor(1.0, dtype=F64))
    mp = PyroModelPath(model)
    n0 = mp.n_invalid_states
    ll = mp.log_likelihood(torch.tensor([[-1.0], [1.0], [-2.0]], dtype=F64))
    assert torch.equal(ll, torch.zeros(3, dtype=F64)) and mp.n_invalid_states == n0
