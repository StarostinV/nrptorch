"""Log-evidence (nrptorch.evidence): stepping stone forward/reverse, TI plain/corrected."""

import math

import pytest
import torch

from nrptorch import NRPT, AdaptationConfig, DiagNormalReference, GeometricPath, RandomWalkMH
from nrptorch.evidence import EvidenceAccumulator

F64 = torch.float64
D, REF, MU, S = 4, 3.0, 2.0, 0.2
TRUTH = D * (-0.5 * MU ** 2 / (REF ** 2 + S ** 2) - 0.5 * math.log(2 * math.pi * (REF ** 2 + S ** 2)))
METHODS = ("ss", "ss_reverse", "ti", "ti_corrected")


def prior(D=D, ref=REF):
    return DiagNormalReference(torch.zeros(D, dtype=F64), torch.full((D,), ref, dtype=F64))


def loglik(x, mu=MU):
    return (-0.5 * ((x - mu) / S) ** 2 - math.log(S * math.sqrt(2 * math.pi))).sum(-1)


class ExactTempered:
    """Exact draws from prior x L^beta for the Gaussian model above: idealized local exploration,
    so only the estimators' own error remains."""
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


def make(K, explorer=None, path=None, B=16, seed=0, dtype=F64, warmup=1024, **kw):
    path = path or GeometricPath(prior().log_prob, prior().sample, log_likelihood=loglik)
    exact = explorer is None
    smp = NRPT(path, ExactTempered() if exact else explorer, n_temperatures=K, n_ladders=B,
               dtype=dtype, seed=seed, **kw)
    cfg = AdaptationConfig(adapt_step_size=not exact, adapt_precond=not exact)
    st, _ = smp.warmup(smp.initialize(), warmup, adaptation=cfg)
    return smp, st


def run(K, n=4000, **kw):
    smp, st = make(K, **kw)
    return smp.sample(st, n, thin=n).evidence


# ------------------------------------------------------------------ exact identities
def test_reference_equals_target_gives_zero():
    q = prior()
    path = GeometricPath(q.log_prob, q.sample, log_target=q.log_prob)  # score 0 everywhere
    e = run(8, n=300, explorer=RandomWalkMH(0.5), path=path, warmup=256)
    for m in METHODS:  # to rounding (stepping stone subtracts log N from a log-sum-exp)
        assert abs(getattr(e, "log_z_" + m)) < 1e-12


def test_scaled_reference_gives_c_exactly():
    q, c = prior(), -3.7
    path = GeometricPath(q.log_prob, q.sample, log_target=lambda x: q.log_prob(x) + c)
    e = run(8, n=300, explorer=RandomWalkMH(0.5), path=path, warmup=256)
    for m in METHODS:
        assert abs(getattr(e, "log_z_" + m) - c) < 1e-12


@pytest.mark.parametrize("shift", [1e5, -1e5])
def test_constant_shift_in_log_likelihood(shift):
    """log L + c gives log Z + c for every estimator: same trajectory (ratios do not change), and
    the log-domain accumulation must not over/underflow (h * 1e5 is ~ 1e3 here: a naive mean of
    exp(h s) overflows / underflows)."""
    a = run(16, n=500, explorer=RandomWalkMH(0.5), warmup=256)
    path = GeometricPath(prior().log_prob, prior().sample, log_likelihood=lambda x: loglik(x) + shift)
    b = run(16, n=500, explorer=RandomWalkMH(0.5), path=path, warmup=256)
    for m in METHODS:
        za, zb = getattr(a, "log_z_" + m), getattr(b, "log_z_" + m)
        assert math.isfinite(zb) and abs((zb - za) - shift) < 1e-8 * abs(shift)


# ------------------------------------------------------------------ analytic evidence
def test_exact_exploration_matches_analytic_evidence():
    e = run(32)
    for m in ("ss", "ss_reverse", "ti_corrected"):
        z, se = getattr(e, "log_z_" + m), getattr(e, "mcse_" + m)
        assert abs(z - TRUTH) < 4 * se + 0.01, m
    assert e.log_z == e.log_z_ss and e.mcse == e.mcse_ss
    assert e.log_z_units["ss"].shape == (16,) and e.n_units == 16 and not e.support_mismatch
    assert e.betas.shape == (1, 32) and e.score_mean.shape == (1, 32)


def test_random_walk_matches_analytic_evidence():
    e = run(32, n=6000, explorer=RandomWalkMH(0.5), warmup=2048)
    assert abs(e.log_z - TRUTH) < 5 * e.mcse + 0.02


def test_support_mismatch_truncated_gaussian():
    """q = N(0, 1), f = q 1{x > 0}: Z = 1/2. Stepping stone recovers log 1/2; TI is -inf
    (E_q[s] = -inf); reverse stepping stone is unavailable (its first ratio needs supp q ⊆ supp f)."""
    q = DiagNormalReference(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64))
    path = GeometricPath(q.log_prob, q.sample, log_target=lambda x: torch.where(
        x[:, 0] > 0, q.log_prob(x), torch.full_like(x[:, 0], float("-inf"))))
    e = run(8, n=3000, explorer=RandomWalkMH(0.5), path=path, warmup=512)
    assert e.support_mismatch
    assert abs(e.log_z - math.log(0.5)) < 4 * e.mcse + 0.01
    assert e.log_z_ti == float("-inf") and e.log_z_ti_corrected == float("-inf")
    assert math.isnan(e.log_z_ss_reverse) and math.isnan(e.mcse_ss_reverse)


def test_float32_sampler_float64_statistics():
    e = run(32, n=4000, explorer=RandomWalkMH(0.5), warmup=2048, dtype=torch.float32)
    assert abs(e.log_z - TRUTH) < 5 * e.mcse + 0.03


# ------------------------------------------------------------------ uncertainty
def test_mcse_is_calibrated_on_iid_scores():
    """Synthetic i.i.d. scores s_k ~ N(m_k, sd_k^2) at each slot: each estimator's population
    value is known (SS: sum h m_i + h^2 sd_i^2 / 2; reverse: sum h m_{i+1} - h^2 sd_{i+1}^2 / 2;
    TI: trapezoid of m; corrected TI: minus h^2 (sd_{i+1}^2 - sd_i^2) / 12). 400 replicates run as
    400 groups of one accumulator; the reported MCSE must match the spread across replicates."""
    g = torch.Generator().manual_seed(0)
    R, L, K, n = 400, 8, 6, 40  # replicates, ladders (units) per replicate, temperatures, sweeps
    betas = torch.tensor([0.0, 0.05, 0.15, 0.35, 0.65, 1.0], dtype=F64)
    m = torch.tensor([-6.0, -3.0, -2.0, -1.5, -1.2, -1.0], dtype=F64)
    sd = torch.tensor([2.0, 1.5, 1.0, 0.8, 0.7, 0.6], dtype=F64)
    acc = EvidenceAccumulator(betas.expand(R * L, K), n_groups=R)
    for _ in range(n):
        acc.update(m + sd * torch.randn(R * L, K, generator=g, dtype=F64))
    e = acc.result()
    h = betas.diff()
    v = sd ** 2
    truth = dict(ss=(h * m[:-1] + h ** 2 * v[:-1] / 2).sum(),
                 ss_reverse=(h * m[1:] - h ** 2 * v[1:] / 2).sum(),
                 ti=(h * (m[1:] + m[:-1]) / 2).sum())
    truth["ti_corrected"] = truth["ti"] - (h ** 2 * (v[1:] - v[:-1]) / 12).sum()
    for k in METHODS:
        z, se = getattr(e, "log_z_" + k), getattr(e, "mcse_" + k)
        ratio = float(z.std()) / float(se.mean())
        assert 0.85 < ratio < 1.18, (k, ratio)
        assert abs(float(z.mean()) - float(truth[k])) < 4 * float(z.std()) / math.sqrt(R) + 0.002, k


def test_merge_equals_one_call():
    """Two sample() calls merged give the statistics of one call over the same sweeps (the RNG
    streams continue across calls, so the scores are identical)."""
    smp, st = make(16, explorer=RandomWalkMH(0.5), warmup=256)
    one = smp.sample(st, 600, thin=600)
    smp2, st2 = make(16, explorer=RandomWalkMH(0.5), warmup=256)
    a = smp2.sample(st2, 250, thin=250)
    b = smp2.sample(a.state, 350, thin=350)
    merged = a.evidence_stats.merge(b.evidence_stats)
    e1, e2 = one.evidence, merged.result()
    for m in METHODS:
        for p in ("log_z_", "mcse_"):
            assert abs(getattr(e1, p + m) - getattr(e2, p + m)) < 1e-9, (p, m)
    rt = EvidenceAccumulator.from_dict(merged.to_dict()).result()
    assert rt.log_z == e2.log_z


def test_nonfinite_scores_poison_all_estimates():
    acc = EvidenceAccumulator(torch.tensor([[0.0, 0.5, 1.0]] * 4, dtype=F64))
    acc.update(torch.zeros(4, 3, dtype=F64))
    acc.update(torch.tensor([[0.0, float("nan"), 0.0]] + [[0.0, 0.0, 0.0]] * 3, dtype=F64))
    e = acc.result()
    assert e.n_nonfinite_scores == 1
    assert all(math.isnan(getattr(e, "log_z_" + m)) for m in METHODS)


# ------------------------------------------------------------------ groups and ensembles
def test_groups_get_their_own_evidence():
    mus = torch.tensor([2.0, -1.0], dtype=F64)
    path = GeometricPath(prior().log_prob, prior().sample, grouped=True,
                         log_likelihood=lambda x, g: loglik(x, mus[g][:, None]))
    smp = NRPT(path, RandomWalkMH(0.5), n_temperatures=32, n_ladders=16, n_groups=2, dtype=F64, seed=3)
    st, _ = smp.warmup(smp.initialize(), 2048, adapt_schedule=True, adapt_local=True)
    e = smp.sample(st, 5000, thin=5000).evidence
    assert e.log_z.shape == (2,) and e.log_z_units["ss"].shape == (16,) and e.n_units == 8
    for g, m in enumerate(mus.tolist()):
        truth = D * (-0.5 * m ** 2 / (REF ** 2 + S ** 2) - 0.5 * math.log(2 * math.pi * (REF ** 2 + S ** 2)))
        assert abs(float(e.log_z[g]) - truth) < 5 * float(e.mcse[g]) + 0.02


def test_units_are_ensembles():
    from nrptorch import StretchMove
    path = GeometricPath(prior().log_prob, prior().sample, log_likelihood=loglik)
    smp = NRPT(path, StretchMove(), n_temperatures=16, n_ladders=32, ensemble_size=8, dtype=F64, seed=0)
    st, _ = smp.warmup(smp.initialize(), 512, adapt_schedule=True)
    e = smp.sample(st, 1000, thin=1000).evidence
    assert e.n_units == 4 and e.log_z_units["ss"].shape == (4,)
    assert abs(float(e.log_z_units["ss"].mean()) - e.log_z) < 0.5
    assert abs(e.log_z - TRUTH) < 0.5


def _subset(acc, rows):
    """Accumulator restricted to some ladders (one group, units of the same size)."""
    out = EvidenceAccumulator(acc.betas[rows], 1, acc.unit_size)
    out.n = acc.n
    for k in ("n_fin", "n_ninf", "n_nan", "mean", "m2", "lse_f", "lse_r"):
        setattr(out, k, getattr(acc, k)[rows].clone())
    return out


def test_leave_one_out_matches_brute_force_oracle():
    """The O(U) leave-one-unit-out statistics (prefix/suffix log-sum-exp; centered sums) equal a
    brute-force jackknife that recomputes each estimate on the remaining units, per group, with
    ensembles (W = 2) and a -inf score in one unit at an inner slot."""
    g = torch.Generator().manual_seed(1)
    G, Ug, W, K = 2, 5, 2, 5
    B = G * Ug * W
    betas = torch.tensor([0.0, 0.1, 0.3, 0.6, 1.0], dtype=F64).expand(B, K)
    acc = EvidenceAccumulator(betas, G, W)
    for t in range(30):
        s = torch.randn(B, K, generator=g, dtype=F64) * 2 - 3 + torch.arange(B, dtype=F64)[:, None] * 0.05
        acc.update(s)
    e = acc.result()
    for grp in range(G):
        units = [list(range((grp * Ug + u) * W, (grp * Ug + u + 1) * W)) for u in range(Ug)]
        full = _subset(acc, sum(units, [])).result()
        for m in METHODS:
            assert abs(getattr(full, "log_z_" + m) - float(getattr(e, "log_z_" + m)[grp])) < 1e-10
            loo = torch.tensor([getattr(_subset(acc, sum(units[:u] + units[u + 1:], [])).result(), "log_z_" + m)
                                for u in range(Ug)], dtype=F64)
            se = math.sqrt((Ug - 1) / Ug * float(((loo - loo.mean()) ** 2).sum()))
            assert abs(se - float(getattr(e, "mcse_" + m)[grp])) < 1e-10, m
            one = torch.tensor([getattr(_subset(acc, units[u]).result(), "log_z_" + m) for u in range(Ug)])
            assert torch.allclose(one, e.log_z_units[m][grp * Ug:(grp + 1) * Ug].float(), atol=1e-6)


def test_finalization_memory_is_linear_in_units():
    acc = EvidenceAccumulator(torch.linspace(0, 1, 32, dtype=F64).expand(8192, 32))
    acc.update(torch.zeros(8192, 32, dtype=F64))
    e = acc.result()  # a (U, U, K) intermediate would need ~16 GiB here
    assert e.n_units == 8192 and e.mcse < 1e-9  # constant scores: zero up to rounding


def test_review_r2_edge_cases():
    # per-unit reverse estimates are masked under support mismatch, like the pooled one
    acc = EvidenceAccumulator(torch.tensor([[0.0, 1.0]] * 4, dtype=F64))
    acc.update(torch.tensor([[float("-inf"), 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=F64))
    e = acc.result()
    assert e.support_mismatch and torch.isnan(e.log_z_units["ss_reverse"]).all()
    # merged accumulators keep their layout: two groups with constant scores 0 and 2
    b = torch.tensor([[0.0, 1.0]] * 4, dtype=F64)
    a1, a2 = EvidenceAccumulator(b, n_groups=2), EvidenceAccumulator(b, n_groups=2)
    for a in (a1, a2):
        a.update(torch.tensor([[0.0, 0.0]] * 2 + [[2.0, 2.0]] * 2, dtype=F64))
    assert torch.allclose(a1.merge(a2).result().log_z, torch.tensor([0.0, 2.0], dtype=F64))
    with pytest.raises(ValueError):
        a1.merge(EvidenceAccumulator(b, n_groups=1))
    # merging with an empty accumulator at extreme finite scores keeps M2 exact
    big = EvidenceAccumulator(torch.tensor([[0.0, 1.0]], dtype=F64))
    big.update(torch.tensor([[1e155, 1e155]], dtype=F64))
    merged = big.merge(EvidenceAccumulator(torch.tensor([[0.0, 1.0]], dtype=F64)))
    assert torch.equal(merged.m2, big.m2) and torch.equal(merged.mean, big.mean)


def test_ti_moments_have_no_cancellation():
    """Review r3: unit means far from the group mean (+-1e9) must not erase the within-unit
    variance (a centered-sum formula returned 0 for corrected TI and its MCSE here)."""
    t = lambda x: torch.tensor(x, dtype=F64)  # noqa: E731
    a = EvidenceAccumulator(t([[0, 1], [0, 1]]))
    m, d = t([[1e9, -1e9], [-1e9, 1e9]]), t([[1, 2], [3, 4]])
    a.update(m - d)
    a.update(m + d)
    e = a.result()
    assert torch.allclose(e.log_z_units["ti_corrected"], t([-0.5, -7 / 6]), atol=1e-6)
    assert abs(e.mcse_ti_corrected - 1 / 3) < 1e-6
