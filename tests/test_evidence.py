"""Stepping-stone log-evidence (nrptorch.evidence) accumulated by NRPT.sample."""

import math

import pytest
import torch

from nrptorch import NRPT, DiagNormalReference, GeometricPath, RandomWalkMH

F64 = torch.float64
D, REF, MU, S = 4, 3.0, 2.0, 0.2
TRUTH = D * (-0.5 * MU ** 2 / (REF ** 2 + S ** 2) - 0.5 * math.log(2 * math.pi * (REF ** 2 + S ** 2)))


def prior(D=D):
    return DiagNormalReference(torch.zeros(D, dtype=F64), torch.full((D,), REF, dtype=F64))


def loglik(x, mu=MU):
    return (-0.5 * ((x - mu) / S) ** 2 - math.log(S * math.sqrt(2 * math.pi))).sum(-1)


class ExactTempered:
    """Exact draws from prior x L^beta for the Gaussian model above (precision (1/REF^2 + beta/S^2),
    mean beta MU / S^2 / precision): idealized local exploration, so only the stepping-stone
    error remains."""
    name = "exact"
    target_accept = 0.5
    step_size = 1.0

    @staticmethod
    def default_step(D):
        return 1.0

    def initial_step_size(self, K, device, dtype):
        return torch.ones(K, device=device, dtype=dtype)

    def draw(self, N, D, generator, device, dtype):
        return (torch.randn(N, D, generator=generator, device=device, dtype=dtype),)

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None):
        (z,) = rand
        b = beta[:, None]
        prec = 1 / REF ** 2 + b / S ** 2
        y = b * MU / S ** 2 / prec + z / prec.sqrt()
        lq, sc = path.components(y, group)
        n = x.shape[0]
        return y, lq, sc, torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)


def run(K, explorer=None, ll=loglik, n=4000, warmup=1024, B=16, seed=0, dtype=F64, **kw):
    from nrptorch import AdaptationConfig
    path = GeometricPath(prior().log_prob, prior().sample, log_likelihood=ll)
    exact = explorer is None
    smp = NRPT(path, ExactTempered() if exact else explorer, n_temperatures=K, n_ladders=B,
               dtype=dtype, seed=seed, **kw)
    cfg = AdaptationConfig(adapt_step_size=not exact, adapt_precond=not exact)
    st, _ = smp.warmup(smp.initialize(), warmup, adaptation=cfg)
    return smp.sample(st, n, thin=n).diagnostics


def test_exact_exploration_matches_analytic_evidence():
    d = run(32)
    assert abs(d["log_evidence"] - TRUTH) < 4 * d["log_evidence_se"] + 0.01
    assert abs(d["log_evidence_backward"] - TRUTH) < 4 * d["log_evidence_se"] + 0.01
    assert d["log_evidence_units"].shape == (16,)
    # forward is biased low and backward high in expectation; their gap shrinks with K
    gap8 = run(8)["log_evidence_backward"] - run(8)["log_evidence"]
    gap32 = d["log_evidence_backward"] - d["log_evidence"]
    assert gap8 > gap32 > -4 * d["log_evidence_se"]


def test_random_walk_matches_analytic_evidence():
    d = run(32, RandomWalkMH(0.5), n=6000, warmup=2048)
    assert abs(d["log_evidence"] - TRUTH) < 5 * d["log_evidence_se"] + 0.02


def test_two_mode_likelihood():
    """Unnormalized two-bump likelihood, analytic evidence under the N(0, REF^2 I) prior."""
    c = torch.tensor([[-2.0] * D, [2.0] * D], dtype=F64)
    s2 = 0.3 ** 2

    def ll(x):
        return torch.logsumexp(-0.5 * ((x[:, None, :] - c) ** 2).sum(-1) / s2, 1)
    truth = math.log(2) + 0.5 * D * math.log(2 * math.pi * s2) + D * (
        -0.5 * 4.0 / (REF ** 2 + s2) - 0.5 * math.log(2 * math.pi * (REF ** 2 + s2)))
    d = run(32, RandomWalkMH(0.5), ll=ll, n=6000, warmup=2048)
    assert abs(d["log_evidence"] - truth) < 5 * d["log_evidence_se"] + 0.03


@pytest.mark.parametrize("shift", [1e5, -1e5])
def test_constant_shift_is_exact(shift):
    """log L + c gives log Z + c to rounding: the MCMC trajectory is identical (ratios and swap
    probabilities do not change), and the log-domain accumulation must not over/underflow (a
    naive mean of exp(dbeta * s) overflows / underflows: dbeta * 1e5 is ~ 1e3 here)."""
    a = run(16, RandomWalkMH(0.5), n=500, warmup=256)
    b = run(16, RandomWalkMH(0.5), ll=lambda x: loglik(x) + shift, n=500, warmup=256)
    assert math.isfinite(b["log_evidence"]) and math.isfinite(b["log_evidence_backward"])
    assert abs((b["log_evidence"] - a["log_evidence"]) - shift) < 1e-8 * abs(shift)
    assert abs((b["log_evidence_backward"] - a["log_evidence_backward"]) - shift) < 1e-8 * abs(shift)
    assert torch.allclose(b["log_evidence_units"] - a["log_evidence_units"],
                          torch.full((16,), shift, dtype=F64), rtol=0, atol=1e-8 * abs(shift))


def test_zero_likelihood_region_and_float32():
    """A likelihood that is exactly zero on part of the prior's support: reference draws there
    have score -inf; the estimate stays finite (no NaN) and close to the truth, also when the
    sampler runs in float32 (accumulators are float64)."""
    def ll(x):
        return torch.where(x[:, 0] > -6.0, loglik(x), torch.full_like(x[:, 0], float("-inf")))
    for dtype in (F64, torch.float32):
        d = run(32, RandomWalkMH(0.5), ll=ll, n=4000, warmup=2048, dtype=dtype)
        assert math.isfinite(d["log_evidence"]) and math.isfinite(d["log_evidence_backward"])
        # the truncated mass is negligible (x0 > -6 has posterior probability ~ 1)
        assert abs(d["log_evidence"] - TRUTH) < 5 * d["log_evidence_se"] + 0.03


def test_groups_get_their_own_evidence():
    mus = torch.tensor([2.0, -1.0], dtype=F64)

    def ll(x, g):
        return loglik(x, mus[g][:, None])
    path = GeometricPath(prior().log_prob, prior().sample, log_likelihood=ll, grouped=True)
    smp = NRPT(path, RandomWalkMH(0.5), n_temperatures=32, n_ladders=16, n_groups=2, dtype=F64, seed=3)
    st, _ = smp.warmup(smp.initialize(), 2048, adapt_schedule=True, adapt_local=True)
    d = smp.sample(st, 5000, thin=5000).diagnostics
    for g, m in enumerate(mus.tolist()):
        truth = D * (-0.5 * m ** 2 / (REF ** 2 + S ** 2) - 0.5 * math.log(2 * math.pi * (REF ** 2 + S ** 2)))
        assert abs(float(d["log_evidence"][g]) - truth) < 5 * float(d["log_evidence_se"][g]) + 0.02
    assert d["log_evidence"].shape == (2,) and d["log_evidence_units"].shape == (16,)


def test_units_are_ensembles():
    from nrptorch import StretchMove
    path = GeometricPath(prior().log_prob, prior().sample, log_likelihood=loglik)
    smp = NRPT(path, StretchMove(), n_temperatures=16, n_ladders=32, ensemble_size=8, dtype=F64, seed=0)
    st, _ = smp.warmup(smp.initialize(), 512, adapt_schedule=True)
    d = smp.sample(st, 1000, thin=1000).diagnostics
    assert d["log_evidence_units"].shape == (4,)
    assert math.isfinite(d["log_evidence"]) and d["log_evidence_se"] > 0
    # each unit pools its W walkers: unit estimates scatter around the pooled one
    assert abs(float(d["log_evidence_units"].mean()) - d["log_evidence"]) < 0.5
    assert abs(d["log_evidence"] - TRUTH) < 0.5
