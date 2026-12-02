import math

import pytest
import torch

from nrptorch import NRPT, AdaptationConfig, RandomWalkMH, ScheduleError, schedule_from_barrier
from nrptorch.adaptation import cumulative_barrier

F64 = torch.float64


def test_round_lengths():
    cfg = AdaptationConfig(first_round=128)
    assert cfg.round_lengths(1000) == [128, 256, 616]
    assert cfg.round_lengths(896) == [128, 256, 512]
    assert cfg.round_lengths(50) == [50]
    assert cfg.round_lengths(0) == []
    for n in (1, 127, 128, 129, 5000):
        assert sum(cfg.round_lengths(n)) == n


def test_schedule_equalizes_piecewise_constant_barrier():
    """If lambda is constant on each old edge, r_i = lambda_i * dbeta_i exactly,
    and the inverted ladder must split the integral of lambda into equal parts."""
    gen = torch.Generator().manual_seed(0)
    K = 9
    betas = torch.cat([torch.zeros(1, dtype=F64),
                       torch.sort(torch.rand(K - 2, generator=gen, dtype=F64)).values,
                       torch.ones(1, dtype=F64)])
    lam = 0.5 + 5 * torch.rand(K - 1, generator=gen, dtype=F64)
    rej = lam * betas.diff()
    new = schedule_from_barrier(betas, rej, floor=0.0)

    def Lam(b):  # exact cumulative barrier of the piecewise-constant lambda
        out = 0.0
        for i in range(K - 1):
            lo, hi = float(betas[i]), float(betas[i + 1])
            out += float(lam[i]) * max(0.0, min(b, hi) - lo)
        return out
    vals = torch.tensor([Lam(float(b)) for b in new], dtype=F64)
    torch.testing.assert_close(vals.diff(), torch.full((K - 1,), float(rej.sum()) / (K - 1),
                                                       dtype=F64), rtol=1e-10, atol=1e-12)
    assert new[0] == 0 and new[-1] == 1 and (new.diff() > 0).all()


def test_schedule_fixed_points_and_degenerate_inputs():
    betas = torch.linspace(0, 1, 6, dtype=F64)
    torch.testing.assert_close(schedule_from_barrier(betas, torch.full((5,), 0.3, dtype=F64)), betas)
    assert torch.equal(schedule_from_barrier(betas, torch.zeros(5, dtype=F64)), betas)
    nan = torch.tensor([0.1, math.nan, 0.1, 0.1, 0.1], dtype=F64)
    assert torch.equal(schedule_from_barrier(betas, nan), betas)
    # all barrier on the first edge: floor keeps the ladder strictly increasing
    spike = torch.tensor([1.0, 0, 0, 0, 0], dtype=F64)
    new = schedule_from_barrier(betas, spike, floor=1e-8, min_spacing=1e-6)
    assert (new.diff() >= 1e-6 * (1 - 1e-9)).all() and new[-1] == 1
    with pytest.raises(ScheduleError):
        schedule_from_barrier(betas, spike, min_spacing=0.3)


def test_cumulative_barrier():
    lam = cumulative_barrier(torch.linspace(0, 1, 4, dtype=F64), torch.tensor([0.1, 0.0, 0.2], dtype=F64), 0.05)
    torch.testing.assert_close(lam, torch.tensor([0, 0.1, 0.15, 0.35], dtype=F64))


def gaussian_barrier(model, n=200000, grid=201, seed=0):
    """Independent MC estimate of Lambda = int_0^1 0.5 E|s(X)-s(Y)| dbeta for
    the conftest Gaussian (exact tempered draws)."""
    g = torch.Generator().manual_seed(seed)
    bs = torch.linspace(0, 1, grid, dtype=F64)
    lam = []
    for b in bs:
        m, v = model.tempered_moments(float(b))
        X = m + v.sqrt() * torch.randn(n, model.D, generator=g, dtype=F64)
        Y = m + v.sqrt() * torch.randn(n, model.D, generator=g, dtype=F64)
        lam.append(0.5 * (model.log_likelihood(X) - model.log_likelihood(Y)).abs().mean())
    lam = torch.stack(lam)
    return float(torch.trapezoid(lam, bs))


@pytest.mark.slow
def test_adapted_barrier_matches_analytic_and_params_freeze():
    from conftest import GaussianModel
    model = GaussianModel(D=2, sigma=0.3)
    s = NRPT(model.path(), RandomWalkMH(0.5), n_temperatures=24, n_ladders=32, dtype=F64, seed=3)
    st, info = s.warmup(s.initialize(), 3000, adapt_schedule=True, adapt_local=True)
    assert len(info["rounds"]) == 4
    # frozen in production
    snap = (st.betas.clone(), st.step_size.clone(), st.precond_diag.clone())
    res = s.sample(st, 3000)
    for a, b in zip(snap, (res.state.betas, res.state.step_size, res.state.precond_diag)):
        assert torch.equal(a, b)
    assert st.diagnostics.n_sweeps == 0  # production diagnostics reset
    d = res.diagnostics
    Lam = gaussian_barrier(model)
    # small-gap approximation at K=24 (measured 0.3% off on 2 Dec 2026); 5% tolerance
    assert abs(d["barrier_estimate"] - Lam) < 0.05 * Lam, (d["barrier_estimate"], Lam)
    # equal-barrier ladder: per-edge rejections roughly equal
    r = d["edge_rejection"]
    assert float(r.max() / r.min()) < 1.6, r
    # step-size tuning hits the target at every explored slot
    acc = d["local_accept_rate"][1:]
    assert (acc - 0.234).abs().max() < 0.04, acc
    # posterior still correct after adaptation (independent-ladder z)
    x = res.samples
    m, v = model.tempered_moments(1.0)
    B = x.shape[1]
    lm = x.mean(0)
    z = (lm.mean(0) - m) / (lm.std(0) / math.sqrt(B))
    assert z.abs().max() < 4.5, z


def test_adaptation_respects_float32_and_checkpoint(tmp_path):
    from conftest import GaussianModel
    model = GaussianModel(D=2, sigma=0.3)
    s = NRPT(model.path(), RandomWalkMH(0.5), n_temperatures=8, n_ladders=4,
             dtype=torch.float32, seed=1)
    st, _ = s.warmup(s.initialize(), 600, adaptation=AdaptationConfig(first_round=64))
    assert st.betas.dtype == torch.float32 and (st.betas.diff() > 0).all()
    assert not torch.equal(st.betas, torch.linspace(0, 1, 8))
    torch.save(s.checkpoint(st), tmp_path / "c.pt")
    s2 = NRPT(model.path(), RandomWalkMH(0.5), n_temperatures=8, n_ladders=4,
              dtype=torch.float32, seed=1)
    st2 = s2.restore(torch.load(tmp_path / "c.pt", weights_only=False))
    assert torch.equal(st2.betas, st.betas) and torch.equal(s2.betas, st.betas)
    assert torch.equal(st2.precond_diag, st.precond_diag)
    r1, r2 = s.sample(st, 20), s2.sample(st2, 20)
    assert torch.equal(r1.samples, r2.samples)


def test_schedule_only_and_local_only_flags():
    from conftest import GaussianModel
    model = GaussianModel(D=2, sigma=0.3)
    s = NRPT(model.path(), RandomWalkMH(0.5), n_temperatures=6, n_ladders=4, dtype=F64)
    st0 = s.initialize()
    st, _ = s.warmup(st0, 400, adapt_schedule=True)
    assert torch.equal(st.step_size, st0.step_size) and torch.equal(st.precond_diag, st0.precond_diag)
    s = NRPT(model.path(), RandomWalkMH(0.5), n_temperatures=6, n_ladders=4, dtype=F64)
    st, _ = s.warmup(s.initialize(), 400, adapt_local=True)
    assert torch.equal(st.betas, torch.linspace(0, 1, 6, dtype=F64))
    assert not torch.equal(st.step_size, st0.step_size)


@pytest.mark.parametrize("kw", [dict(first_round=0), dict(discard_frac=1.0), dict(rm_kappa=0.4),
                                dict(min_step=0.0), dict(damping=1.0), dict(target_accept=1.2)])
def test_config_validation(kw):
    with pytest.raises(ValueError):
        AdaptationConfig(**kw)
