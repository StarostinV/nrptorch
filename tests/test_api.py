"""nrptorch.sample: the one-call interface."""

import math
import warnings

import pytest
import torch

import nrptorch
from nrptorch import MALA, DiagNormalReference

F64 = torch.float64


def gauss_ll(mu=1.0, s=0.5):
    def ll(x):
        return (-0.5 * ((x - mu) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))).sum(-1)
    return ll


def conjugate(D=3, ref=2.0, mu=1.0, s=0.5):
    prec = 1 / ref ** 2 + 1 / s ** 2
    mean, sd = (mu / s ** 2) / prec, prec ** -0.5
    logz = D * (-0.5 * mu ** 2 / (ref ** 2 + s ** 2) - 0.5 * math.log(2 * math.pi * (ref ** 2 + s ** 2)))
    return mean, sd, logz


def test_conjugate_posterior_and_evidence_with_torch_prior():
    D = 3
    prior = torch.distributions.Normal(torch.zeros(D, dtype=F64), 2.0)
    res = nrptorch.sample(gauss_ll(), prior, n_samples=3000, warmup=1024, n_temperatures=16,
                          dtype=F64, seed=0)
    mean, sd, logz = conjugate(D)
    x = res.samples.reshape(-1, D)
    ess = min(c["ess_bulk"] for c in res.coordinate_summary.values())
    assert torch.allclose(x.mean(0), torch.full((D,), mean, dtype=F64), atol=5 * sd / math.sqrt(ess))
    assert torch.allclose(x.std(0), torch.full((D,), sd, dtype=F64), rtol=0.05)
    assert abs(res.log_evidence - logz) < 5 * res.evidence.mcse + 0.02
    assert res.warnings == []
    s = res.summary()
    assert set(s["coordinates"]) == {"x[0]", "x[1]", "x[2]"} and s["warnings"] == []
    assert "log evidence" in str(res)


def test_log_target_with_reference_and_nrptorch_reference():
    D = 2
    ref = DiagNormalReference(torch.zeros(D, dtype=F64), torch.full((D,), 2.0, dtype=F64))
    ll = gauss_ll()
    res = nrptorch.sample(log_target=lambda x: ref.log_prob(x) + ll(x), reference=ref,
                          n_samples=2000, warmup=1024, n_temperatures=16, dtype=F64, seed=1)
    mean, sd, logz = conjugate(D)
    assert abs(float(res.samples.mean()) - mean) < 0.05
    # log_target = log prior + log L is normalized like the posterior numerator: log Z is the same
    assert abs(res.log_evidence - logz) < 5 * res.evidence.mcse + 0.02


def test_reproducible_and_explorer_name_equals_object():
    prior = torch.distributions.Normal(torch.zeros(2, dtype=F64), 2.0)
    kw = dict(n_samples=200, warmup=256, n_temperatures=8, dtype=F64, seed=7, warn=False)
    a = nrptorch.sample(gauss_ll(), prior, explorer="mala", **kw)
    b = nrptorch.sample(gauss_ll(), prior, explorer="mala", **kw)
    c = nrptorch.sample(gauss_ll(), prior, explorer=MALA(MALA.default_step(2)), **kw)
    assert torch.equal(a.samples, b.samples) and torch.equal(a.samples, c.samples)


def test_prior_rng_contract():
    ref = nrptorch.TorchDistributionReference(torch.distributions.Normal(torch.zeros(3), 1.0))
    torch.manual_seed(5)
    before = torch.get_rng_state()
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    x1 = ref.sample(4, generator=g1, device="cpu", dtype=F64)
    x2 = ref.sample(4, generator=g2, device="cpu", dtype=F64)
    assert torch.equal(x1, x2) and x1.shape == (4, 3) and x1.dtype == F64
    assert torch.equal(torch.get_rng_state(), before)


def test_invalid_inputs():
    ll = gauss_ll()
    with pytest.raises(ValueError, match="support"):
        nrptorch.sample(ll, torch.distributions.Uniform(torch.zeros(2), torch.ones(2)))
    with pytest.raises(ValueError, match=r"\(D,\)"):
        nrptorch.sample(ll, torch.distributions.Normal(torch.zeros(2, 2), 1.0))
    with pytest.raises(ValueError, match="exactly one"):
        nrptorch.sample(ll, torch.distributions.Normal(torch.zeros(2), 1.0), log_target=ll)
    with pytest.raises(ValueError, match="ensemble_size"):
        nrptorch.sample(ll, torch.distributions.Normal(torch.zeros(2), 1.0), ensemble_size=4)
    with pytest.raises(ValueError, match="explorer"):
        nrptorch.sample(ll, torch.distributions.Normal(torch.zeros(2), 1.0), explorer="nuts")


def test_warnings_fire_on_a_failing_run():
    """Two narrow, far-apart modes and only 3 temperatures: the ladder cannot connect them."""
    D = 2
    c = torch.tensor([[-6.0, 0.0], [6.0, 0.0]], dtype=F64)

    def ll(x):
        return torch.logsumexp(-0.5 * ((x[:, None, :] - c) ** 2).sum(-1) / 0.05 ** 2, 1)
    prior = torch.distributions.Normal(torch.zeros(D, dtype=F64), 10.0)
    with pytest.warns(RuntimeWarning):
        res = nrptorch.sample(ll, prior, n_samples=400, warmup=256, n_temperatures=3, dtype=F64, seed=0)
    text = " ".join(res.warnings)
    assert "swap rejection" in text and "R-hat" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nrptorch.sample(ll, prior, n_samples=50, warmup=64, n_temperatures=3, dtype=F64, warn=False)


def test_ensemble_explorer_by_name():
    prior = torch.distributions.Normal(torch.zeros(2, dtype=F64), 2.0)
    res = nrptorch.sample(gauss_ll(), prior, explorer="stretch", n_samples=500, warmup=256,
                          n_temperatures=8, dtype=F64, seed=0, warn=False)
    assert res.samples.shape == (500, 16, 2)  # W = 2D = 4 walkers, 4 ensembles
    assert res.units.shape == (500, 4, 2) and res.evidence.log_z_units["ss"].shape == (4,)


def test_to_arviz():
    pytest.importorskip("arviz")
    prior = torch.distributions.Normal(torch.zeros(2, dtype=F64), 2.0)
    res = nrptorch.sample(gauss_ll(), prior, n_samples=100, warmup=64, n_temperatures=4, dtype=F64,
                          warn=False)
    idata = res.to_arviz(names=["a", "b"])
    assert set(idata.posterior.data_vars) == {"a", "b"}
    assert idata.posterior["a"].shape == (8, 100)


def test_review_r1_api_fixes():
    ll = gauss_ll()
    p1 = torch.distributions.Normal(torch.zeros(1, dtype=F64), 2.0)
    # DE needs >= 4 walkers: a 1-D prior must not default to W = 2D = 2
    res = nrptorch.sample(ll, p1, explorer="de", n_samples=100, warmup=64, n_temperatures=4,
                          dtype=F64, warn=False)
    assert res.samples.shape[1] == 16 and res.units.shape[1] == 4
    # ensemble detection by the explorer's contract: a Mixture containing a stretch move
    from nrptorch import Mixture, RandomWalkMH, StretchMove
    p2 = torch.distributions.Normal(torch.zeros(2, dtype=F64), 2.0)
    mix = Mixture([(StretchMove(), 1.0), (RandomWalkMH(0.5), 1.0)])
    res = nrptorch.sample(ll, p2, explorer=mix, ensemble_size=4, n_samples=100, warmup=64,
                          n_temperatures=4, dtype=F64, warn=False)
    assert res.units.shape[1] == 4
    # duplicate names rejected before sampling; bad counts rejected
    with pytest.raises(ValueError, match="distinct"):
        nrptorch.sample(ll, p2, names=["a", "a"])
    for kw in (dict(n_ladders=0), dict(warmup=-1), dict(n_samples=0), dict(thin=10, n_samples=5),
               dict(n_samples=4.0), dict(n_ladders=2.0)):
        with pytest.raises(ValueError):
            nrptorch.sample(ll, p2, **kw)


def test_nan_diagnostics_are_not_hidden():
    from nrptorch.api import _warnings
    coords = {"ok": dict(rhat=1.0, ess_bulk=500.0), "bad": dict(rhat=float("nan"), ess_bulk=float("nan"))}
    w = " ".join(_warnings({}, coords, 4))
    assert "R-hat" in w and "ESS" in w


def test_nested_distribution_device():
    ref = nrptorch.TorchDistributionReference(
        torch.distributions.Independent(torch.distributions.Normal(torch.zeros(3, device="meta"), 1.0,
                                                                validate_args=False), 1, validate_args=False))
    assert ref._device().type == "meta"
