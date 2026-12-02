"""Slot-parameter groups: G independent targets / ladders sets in one run."""
import math

import pytest
import torch

from nrptorch import NRPT, AdaptationConfig, GeometricPath, RandomWalkMH, sweep_kernel
from scalar_reference import scalar_sweep

F64 = torch.float64


class GroupedGaussian:
    """Group g: prior N(0, I_D), likelihood N(y_g; x, sigma_g^2 I): a different
    posterior (and barrier) per group, all analytic."""

    def __init__(self, G, D=2, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.G, self.D = G, D
        self.y = 1.0 + torch.rand(G, D, generator=g, dtype=F64) * 2
        self.sigma = torch.linspace(0.15, 0.6, G, dtype=F64)
        from nrptorch import DiagNormalReference
        self.prior = DiagNormalReference(torch.zeros(D, dtype=F64), torch.ones(D, dtype=F64))
        self.calls = []

    def log_likelihood(self, x, group):
        self.calls.append(group.clone())
        y = self.y.to(x)[group]
        s = self.sigma.to(x)[group][:, None]
        return (-0.5 * ((x - y) / s) ** 2 - torch.log(s) - 0.5 * math.log(2 * math.pi)).sum(-1)

    def path(self):
        return GeometricPath(self.prior.log_prob, self.prior.sample,
                             log_likelihood=self.log_likelihood, grouped=True)

    def moments(self, g, beta):
        prec = 1.0 + beta / float(self.sigma[g]) ** 2
        return (beta / float(self.sigma[g]) ** 2) * self.y[g] / prec, torch.full((self.D,), 1 / prec, dtype=F64)

    def exact(self, betas, Bg, gen):
        """betas (G,K) -> exact draws (G*Bg, K, D), ladder-major by group."""
        G, K = betas.shape
        out = torch.empty(G, Bg, K, self.D, dtype=F64)
        for g in range(G):
            for k in range(K):
                m, v = self.moments(g, float(betas[g, k]))
                out[g, :, k] = m + v.sqrt() * torch.randn(Bg, self.D, generator=gen, dtype=F64)
        return out.view(G * Bg, K, self.D)


def test_group_validation():
    m = GroupedGaussian(3)
    with pytest.raises(ValueError):
        NRPT(m.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=7, n_groups=3)
    with pytest.raises(ValueError):
        NRPT(m.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=6)  # grouped path, G = 1
    from conftest import GaussianModel
    with pytest.raises(ValueError):
        NRPT(GaussianModel().path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=6, n_groups=3)


def test_group_index_reaches_density():
    m = GroupedGaussian(3)
    s = NRPT(m.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=6, n_groups=3, dtype=F64)
    st = s.initialize()
    m.calls.clear()
    s.sweep(st)
    ref_call, local_call = m.calls[0], m.calls[1]
    assert ref_call.tolist() == [0, 0, 1, 1, 2, 2]  # one row per ladder
    assert local_call.tolist() == sum([[g] * 3 for g in [0, 0, 1, 1, 2, 2]], [])  # (B, K-1) ladder-major


def test_groups_equal_ungrouped_when_target_ignores_group():
    """Same seed, same slot parameters, target independent of the group: the grouped
    kernels must reproduce the ungrouped run exactly."""
    from conftest import GaussianModel
    gm = GaussianModel(D=3, sigma=0.4)
    ungrouped = NRPT(gm.path(), RandomWalkMH(0.4), n_temperatures=6, n_ladders=6, dtype=F64, seed=3)
    gpath = GeometricPath(gm.prior.log_prob, gm.prior.sample,
                          log_likelihood=lambda x, g: gm.log_likelihood(x), grouped=True)
    for ex in ("deo", "reversible"):
        a = NRPT(gm.path(), RandomWalkMH(0.4), n_temperatures=6, n_ladders=6, dtype=F64, seed=3, exchange=ex)
        b = NRPT(gpath, RandomWalkMH(0.4), n_temperatures=6, n_ladders=6, dtype=F64, seed=3, exchange=ex,
                 n_groups=3)
        ra, rb = a.sample(a.initialize(), 40), b.sample(b.initialize(), 40)
        assert torch.equal(ra.samples, rb.samples)
        assert torch.equal(ra.state.replica_id, rb.state.replica_id)
        assert torch.equal(rb.state.diagnostics.group_edge_attempts.sum(0), ra.state.diagnostics.edge_attempts)
    del ungrouped


@pytest.mark.parametrize("exchange", ["deo", "reversible"])
def test_grouped_sweep_matches_scalar_reference(exchange):
    m = GroupedGaussian(3, D=2)
    s = NRPT(m.path(), RandomWalkMH(0.5), n_temperatures=5, n_ladders=6, n_groups=3, dtype=F64,
             seed=11, exchange=exchange)
    st = s.initialize()
    g = torch.Generator().manual_seed(2)
    betas = torch.cat([torch.zeros(3, 1, dtype=F64), torch.sort(torch.rand(3, 3, generator=g, dtype=F64), 1).values,
                       torch.ones(3, 1, dtype=F64)], 1)
    st = st.replace(betas=betas, step_size=0.2 + torch.rand(3, 5, generator=g, dtype=F64),
                    precond_diag=0.3 + torch.rand(3, 5, 2, generator=g, dtype=F64))
    for _ in range(4):
        rand = s.draw_randomness(st)
        ref = scalar_sweep(s.path, st, rand)
        new = sweep_kernel(s.path, s.explorer, st, rand, s.pairs)
        for a, b in zip((new.x, new.log_q, new.score, new.replica_id), ref):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        st = new


def test_grouped_product_law_with_distinct_ladders():
    G, Bg, K = 3, 12000, 5
    m = GroupedGaussian(G, D=2, seed=1)
    s = NRPT(m.path(), RandomWalkMH(0.6), n_temperatures=K, n_ladders=G * Bg, n_groups=G,
             dtype=F64, seed=4)
    g = torch.Generator().manual_seed(9)
    betas = torch.stack([torch.tensor([0, .1, .3, .6, 1.]), torch.tensor([0, .02, .05, .4, 1.]),
                         torch.tensor([0, .3, .5, .7, 1.])]).to(F64)
    st = s.initialize(m.exact(betas, Bg, g))
    st = st.replace(betas=betas, step_size=torch.full((G, K), 0.6, dtype=F64))
    s.betas = betas
    for _ in range(4):
        st = s.sweep(st)
    zmax = 0.0
    x = st.x.view(G, Bg, K, 2)
    for gi in range(G):
        for k in range(K):
            mu, v = m.moments(gi, float(betas[gi, k]))
            xm, xv = x[gi, :, k].mean(0), x[gi, :, k].var(0)
            zmax = max(zmax, float(((xm - mu) / (v / Bg).sqrt()).abs().max()),
                       float(((xv - v) / (v * math.sqrt(2 / Bg))).abs().max()))
    assert zmax < 4.5, zmax
    assert int(st.diagnostics.group_edge_attempts.sum()) > 0


@pytest.mark.slow
def test_grouped_adaptation_is_per_group():
    G, Bg, K = 3, 8, 12
    m = GroupedGaussian(G, D=2, seed=2)
    s = NRPT(m.path(), RandomWalkMH(0.5), n_temperatures=K, n_ladders=G * Bg, n_groups=G,
             dtype=F64, seed=6)
    st, info = s.warmup(s.initialize(), 3000, adaptation=AdaptationConfig())
    assert st.betas.shape == (G, K) and st.step_size.shape == (G, K) and st.precond_diag.shape == (G, K, 2)
    # sharper likelihood (smaller sigma) -> larger barrier -> different ladders
    assert not torch.allclose(st.betas[0], st.betas[-1], atol=1e-3)
    res = s.sample(st, 3000)
    d = res.diagnostics
    gb = d["group_barrier_estimate"]
    assert gb[0] > gb[-1]  # group 0 has the smallest sigma
    gr = d["group_edge_rejection"]
    assert float((gr.max(1).values / gr.min(1).values).max()) < 2.0, gr
    acc = (res.state.diagnostics.group_local_accepts.double() / res.state.diagnostics.group_local_attempts.clamp(min=1))[:, 1:]
    assert (acc - 0.234).abs().max() < 0.06, acc
    # preconditioner is per group: the cold-slot variance estimate must follow each group's
    # own posterior variance (sigma_g^2 / (sigma_g^2 + 1) per coordinate), in group order
    post_var = torch.tensor([float(m.moments(gi, 1.0)[1][0]) for gi in range(G)], dtype=F64)
    cold_pre = st.precond_diag[:, -1].mean(1)
    assert torch.all(cold_pre.diff() > 0) and torch.all(post_var.diff() > 0)
    torch.testing.assert_close(cold_pre, post_var, rtol=0.35, atol=0.0)
    x = res.samples.view(3000, G, Bg, 2)
    for gi in range(G):
        mu, v = m.moments(gi, 1.0)
        lm = x[:, gi].mean(0)  # per-ladder means (Bg, 2)
        z = (lm.mean(0) - mu) / (lm.std(0) / math.sqrt(Bg))
        assert z.abs().max() < 5.0, (gi, z)


def test_grouped_checkpoint_roundtrip(tmp_path):
    m = GroupedGaussian(2)
    mk = lambda: NRPT(m.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=4, n_groups=2,
                      dtype=F64, seed=1)
    a = mk()
    st, _ = a.warmup(a.initialize(), 300, adaptation=AdaptationConfig(first_round=64))
    torch.save(a.checkpoint(st), tmp_path / "c.pt")
    b = mk()
    st2 = b.restore(torch.load(tmp_path / "c.pt", weights_only=False))
    assert torch.equal(st2.betas, st.betas) and torch.equal(b.betas, st.betas)
    assert torch.equal(a.sample(st, 10).samples, b.sample(st2, 10).samples)


def test_grouped_predicted_round_trip_is_per_group():
    from nrptorch import Diagnostics
    d = Diagnostics.zeros(4, 3, "cpu", G=2)
    d = d.__class__(**{**d.__dict__,
                       "edge_attempts": torch.tensor([10, 10]), "edge_rejection_sum": torch.tensor([4.5, 4.5], dtype=F64),
                       "group_edge_attempts": torch.tensor([[5, 5], [5, 5]]),
                       "group_edge_rejection_sum": torch.tensor([[0.0, 0.0], [4.5, 4.5]], dtype=F64),
                       "n_sweeps": 1})
    s = d.summary("deo")
    assert abs(s["predicted_round_trip_rate"] - 0.5 * (0.5 + 1 / (2 + 2 * 2 * 9))) < 1e-12
