import math

import pytest
import torch

from nrptorch import NRPT, GeometricPath, NonFiniteError, RandomWalkMH, ShapeError
from nrptorch.paths import DiagNormalReference

F64 = torch.float64


def ladder_z(values, target):
    """z-score of the across-ladder mean against a target, using the spread
    of per-ladder estimates (independent ladders) as the standard error."""
    B = values.shape[0]
    return (values.mean(0) - target) / (values.std(0) / math.sqrt(B))


@pytest.mark.slow
def test_gaussian_posterior_moments(gauss):
    B, K = 32, 8
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=K, n_ladders=B,
             dtype=F64, seed=1)
    st = s.initialize()
    st, _ = s.warmup(st, 500)
    res = s.sample(st, 3000)
    x = res.samples  # (S,B,D)
    m, v = gauss.tempered_moments(1.0)
    assert x.shape == (3000, B, gauss.D)
    zm = ladder_z(x.mean(0), m)
    zv = ladder_z(((x - m) ** 2).mean(0), v)
    assert zm.abs().max() < 4.5 and zv.abs().max() < 4.5, (zm, zv)
    d = res.diagnostics
    assert d["n_sweeps"] == 3000 and d["round_trip_rate"] > 0
    assert torch.isfinite(d["edge_rejection"]).all()
    assert d["nonfinite_local"] == 0 and d["nonfinite_exchange"] == 0


class Bimodal:
    """1-D target 0.3 N(-4, 0.5^2) + 0.7 N(4, 0.5^2), reference N(0, 5^2)."""
    w, mu, sd = (0.3, 0.7), (-4.0, 4.0), 0.5

    def __init__(self):
        self.ref = DiagNormalReference(torch.zeros(1, dtype=F64), torch.full((1,), 5.0, dtype=F64))

    def log_target(self, x):
        comps = [math.log(w) - 0.5 * ((x[:, 0] - m) / self.sd) ** 2 - math.log(self.sd)
                 - 0.5 * math.log(2 * math.pi) for w, m in zip(self.w, self.mu)]
        return torch.logsumexp(torch.stack(comps), 0)

    def path(self):
        return GeometricPath(self.ref.log_prob, self.ref.sample, log_target=self.log_target)


@pytest.mark.slow
@pytest.mark.parametrize("exchange", ["deo", "reversible"])
def test_bimodal_mode_weights(exchange):
    tgt = Bimodal()
    B, K = 32, 12
    s = NRPT(tgt.path(), RandomWalkMH(0.8), n_temperatures=K, n_ladders=B,
             exchange=exchange, dtype=F64, seed=4)
    st = s.initialize()
    st, _ = s.warmup(st, 500)
    res = s.sample(st, 4000)
    frac_left = (res.samples[..., 0] < 0).double().mean(0)  # (B,)
    z = ladder_z(frac_left[:, None], torch.tensor([0.3], dtype=F64))
    assert abs(float(z)) < 4.5, (frac_left.mean(), z)
    # cold slot must actually have switched modes in every ladder
    switched = ((res.samples[..., 0] < 0).any(0) & (res.samples[..., 0] > 0).any(0))
    assert switched.all()
    assert res.diagnostics["round_trip_rate"] > 0


def test_deo_round_trips_beat_reversible(gauss):
    rates = {}
    for ex in ("deo", "reversible"):
        s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=16, n_ladders=32,
                 exchange=ex, dtype=F64, seed=2)
        st, _ = s.warmup(s.initialize(), 200)
        rates[ex] = s.sample(st, 1500).diagnostics["round_trip_rate"]
    assert rates["deo"] > 1.5 * rates["reversible"], rates


def test_parity_alternates_across_chunks_and_resume(gauss, tmp_path):
    def make():
        return NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=5, n_ladders=3,
                    dtype=F64, seed=9)
    a = make()
    st_a = a.initialize()
    full = a.sample(st_a, 8)
    b = make()
    st_b = b.initialize()
    r1 = b.sample(st_b, 3)
    assert r1.state.parity == 1  # odd chunk ends on the other parity
    torch.save(b.checkpoint(r1.state), tmp_path / "ck.pt")
    c = make()
    st_c = c.restore(torch.load(tmp_path / "ck.pt", weights_only=False))
    r2 = c.sample(st_c, 5)
    assert torch.equal(torch.cat([r1.samples, r2.samples]), full.samples)
    for f in ("x", "log_q", "score", "replica_id"):
        assert torch.equal(getattr(r2.state, f), getattr(full.state, f))
    assert r2.state.parity == full.state.parity and r2.state.sweep_index == 8
    assert torch.equal(r2.state.diagnostics.round_trips, full.state.diagnostics.round_trips)


def test_thin_and_buffer_copies(gauss):
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=2, dtype=F64, seed=1)
    st = s.initialize()
    res = s.sample(st, 10, thin=3)
    assert res.samples.shape == (3, 2, gauss.D)
    assert not torch.equal(res.samples[0], res.samples[1])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_device_parity_under_supplied_randomness(gauss, device):
    from nrptorch import sweep_kernel
    from nrptorch.sampler import SweepRandomness
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=6, n_ladders=4, dtype=F64, seed=5)
    st = s.initialize()
    rand = s.draw_randomness(st)
    ref = sweep_kernel(s.path, s.explorer, st, rand, s.pairs)
    mv = lambda t: t.to(device)
    st_d = st.from_dict(st.to_dict(), device=device)
    rand_d = SweepRandomness(rand.parity, mv(rand.x_ref),
                             tuple(tuple(mv(t) for t in r) for r in rand.local),
                             mv(rand.log_u_exchange))
    out = sweep_kernel(s.path, s.explorer, st_d, rand_d, None)
    for f in ("x", "log_q", "score", "replica_id"):
        torch.testing.assert_close(getattr(out, f).cpu(), getattr(ref, f))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_runs_on_cuda_float32(gauss):
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=8, n_ladders=16,
             device="cuda", dtype=torch.float32, seed=0)
    st, _ = s.warmup(s.initialize(), 50)
    res = s.sample(st, 100)
    assert res.samples.device.type == "cuda" and res.samples.dtype == torch.float32
    assert torch.isfinite(res.samples).all()


# ---------------------------------------------------------------- failures
def test_rejects_both_or_neither_density(gauss):
    with pytest.raises(ValueError):
        GeometricPath(gauss.prior.log_prob, gauss.prior.sample,
                      log_likelihood=gauss.log_likelihood, log_target=gauss.log_likelihood)
    with pytest.raises(ValueError):
        GeometricPath(gauss.prior.log_prob, gauss.prior.sample)


def test_rejects_bad_density_shape(gauss):
    path = GeometricPath(gauss.prior.log_prob, gauss.prior.sample,
                         log_likelihood=lambda x: gauss.log_likelihood(x)[:, None])
    s = NRPT(path, RandomWalkMH(0.5), n_temperatures=3, n_ladders=2, dtype=F64)
    with pytest.raises(ShapeError):
        s.initialize()


@pytest.mark.parametrize("betas", [[0.0, 0.5, 0.5, 1.0], [0.1, 1.0], [0.0, 0.9], [0.0]])
def test_rejects_bad_ladder(gauss, betas):
    with pytest.raises(ValueError):
        NRPT(gauss.path(), RandomWalkMH(0.5), betas=betas)


def test_rejects_bad_x0_and_invalid_init(gauss):
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=3, n_ladders=2, dtype=F64)
    with pytest.raises(ShapeError):
        s.initialize(torch.zeros(3, 2, gauss.D))
    path = GeometricPath(gauss.prior.log_prob, gauss.prior.sample,
                         log_likelihood=lambda x: torch.full_like(x[:, 0], -math.inf))
    s = NRPT(path, RandomWalkMH(0.5), n_temperatures=3, n_ladders=2, dtype=F64)
    with pytest.raises(ValueError, match="nonfinite"):
        s.initialize(max_retries=3)


def test_target_zero_region_and_nan_handling():
    ref = DiagNormalReference(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64))

    def loglik(x):  # zero likelihood for x < 0, NaN for x > 3
        out = torch.zeros_like(x[:, 0])
        out = torch.where(x[:, 0] < 0, torch.full_like(out, -math.inf), out)
        return torch.where(x[:, 0] > 3, torch.full_like(out, math.nan), out)

    path = GeometricPath(ref.log_prob, ref.sample, log_likelihood=loglik)
    s = NRPT(path, RandomWalkMH(2.0), n_temperatures=4, n_ladders=64, dtype=F64, seed=3)
    st = s.initialize()  # retries reference draws that are target-zero at beta>0
    assert (st.x[:, 1:] >= 0).all()
    res = s.sample(st, 300)
    assert (res.samples >= 0).all() and (res.samples <= 3).all()
    assert torch.isfinite(res.state.log_q).all()
    assert res.diagnostics["nonfinite_local"] > 0
    s2 = NRPT(path, RandomWalkMH(2.0), n_temperatures=4, n_ladders=64, dtype=F64, seed=3,
              nonfinite="raise")
    with pytest.raises(NonFiniteError):
        s2.sample(s2.initialize(), 300)


def test_restore_rejects_incompatible_checkpoint(gauss):
    a = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=2, dtype=F64)
    ck = a.checkpoint(a.initialize())
    b = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=5, n_ladders=2, dtype=F64)
    with pytest.raises(ValueError):
        b.restore(ck)


# ------------------------------------------------------ review regressions
@pytest.mark.slow
def test_gaussian_posterior_via_log_target_route(gauss):
    path = GeometricPath(gauss.prior.log_prob, gauss.prior.sample,
                         log_target=lambda x: gauss.prior.log_prob(x) + gauss.log_likelihood(x))
    B = 32
    s = NRPT(path, RandomWalkMH(0.5), n_temperatures=8, n_ladders=B, dtype=F64, seed=6)
    st, _ = s.warmup(s.initialize(), 500)
    x = s.sample(st, 3000).samples
    m, v = gauss.tempered_moments(1.0)
    zm = ladder_z(x.mean(0), m)
    c = x - m
    zc = ladder_z((c[..., 0] * c[..., 1]).mean(0)[:, None], torch.zeros(1, dtype=F64))
    # quantiles: P(x_d < m_d) = 0.5
    zq = ladder_z((x < m).double().mean(0), torch.full((gauss.D,), 0.5, dtype=F64))
    # t(31) tails at 4.5 are ~1e-4 per statistic; 5 statistics
    assert max(zm.abs().max(), zc.abs().max(), zq.abs().max()) < 4.5, (zm, zc, zq)


def test_reference_refresh_nonfinite_is_counted_and_confined():
    ref = DiagNormalReference(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64))

    def bad_log_ref(x):  # broken reference evaluator: NaN for x > 0
        lp = ref.log_prob(x)
        return torch.where(x[:, 0] > 0, torch.full_like(lp, math.nan), lp)

    path = GeometricPath(bad_log_ref, ref.sample, log_likelihood=lambda x: torch.zeros_like(x[:, 0]))
    s = NRPT(path, RandomWalkMH(0.1), n_temperatures=2, n_ladders=64, n_local_steps=0,
             dtype=F64, seed=2)
    st = s.initialize(-torch.rand(64, 2, 1, dtype=F64) - 0.1)
    res = s.sample(st, 50)
    assert torch.isfinite(res.state.log_q[:, 1]).all()
    assert (res.samples < 0).all()
    assert res.diagnostics["nonfinite_reference"] > 0
    s2 = NRPT(path, RandomWalkMH(0.1), n_temperatures=2, n_ladders=64, n_local_steps=0,
              dtype=F64, seed=2, nonfinite="raise")
    with pytest.raises(NonFiniteError, match="reference"):
        s2.sample(s2.initialize(-torch.rand(64, 2, 1, dtype=F64) - 0.1), 50)


def _no_graph(*ts):
    for t in ts:
        assert not t.requires_grad and t.grad_fn is None


def test_no_autograd_graph_across_sweeps(gauss):
    from nrptorch import sweep_kernel
    w = torch.tensor(1.0, dtype=F64, requires_grad=True)
    loc = torch.zeros(gauss.D, dtype=F64, requires_grad=True)  # differentiable reference
    ref = DiagNormalReference(loc, torch.ones(gauss.D, dtype=F64))
    path = GeometricPath(ref.log_prob, ref.sample, log_likelihood=lambda x: -w * x[:, 0] ** 2)
    betas = torch.linspace(0, 1, 4, dtype=F64, requires_grad=True)
    step = torch.full((4,), 0.5, dtype=F64, requires_grad=True) * 1  # graph-bearing, length K
    s = NRPT(path, RandomWalkMH(step), betas=betas,
             n_ladders=3, dtype=F64)
    x0 = (torch.zeros(1, 1, gauss.D, dtype=F64, requires_grad=True) * 1).expand(3, 4, gauss.D)
    for st in (s.initialize(), s.initialize(x0)):
        _no_graph(st.x, st.score, st.log_q, st.betas, st.step_size)
        rand = s.draw_randomness(st)
        _no_graph(rand.x_ref, *rand.local[0], rand.log_u_exchange)
        new = sweep_kernel(s.path, s.explorer, st, rand, s.pairs)  # direct kernel call
        _no_graph(new.x, new.score, new.log_q, new.diagnostics.edge_accept_prob_sum)
        new = s.sweep(st)
        _no_graph(new.x, new.score, new.log_q)
        res = s.sample(st, 5)
        st2, _ = s.warmup(res.state, 3)
        _no_graph(res.samples, st2.score, st2.log_q, st2.x, st2.betas,
                  st2.diagnostics.edge_accept_prob_sum)


def test_float32_cast_ladder_rejected(gauss):
    with pytest.raises(ValueError, match="cast"):
        NRPT(gauss.path(), RandomWalkMH(0.5), betas=[0, 0.5, 0.500000001, 1], dtype=torch.float32)


def test_thinning_invariant_to_chunking(gauss):
    def make():
        return NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=2, dtype=F64, seed=8)
    a = make()
    full = a.sample(a.initialize(), 9, thin=3).samples
    b = make()
    r1 = b.sample(b.initialize(), 4, thin=3)
    r2 = b.sample(r1.state, 5, thin=3)
    assert full.shape[0] == 3
    assert torch.equal(torch.cat([r1.samples, r2.samples]), full)


def test_warmup_summary_is_call_local_and_reversible_has_no_deo_prediction(gauss):
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=2, dtype=F64,
             exchange="reversible")
    res = s.sample(s.initialize(), 3)
    assert "predicted_round_trip_rate" not in res.diagnostics
    _, info = s.warmup(res.state, 40)  # long enough that every edge is attempted
    assert info["n_sweeps"] == 40
    assert torch.isfinite(info["edge_rejection"]).all()
    assert "predicted_round_trip_rate" not in info


def test_rwm_kernel_rejects_broadcasting_inputs(gauss):
    from nrptorch import rwm_kernel
    ones = torch.ones(2, dtype=F64)
    with pytest.raises(ValueError, match="beta"):
        rwm_kernel(gauss.path(), torch.zeros(2, 2, dtype=F64), ones, ones,
                   torch.ones(2, 1, dtype=F64), ones, torch.ones(2, 2, dtype=F64),
                   torch.zeros(2, 2, dtype=F64), ones)


@pytest.mark.parametrize("parity", [0, 1])
def test_reference_refresh_validation_isolated(parity):
    """One supplied-randomness sweep: a broken refresh is counted on either
    parity (exchange may not even touch slot 0), while a legitimate
    target-zero refresh (finite log_q, score -inf) raises no counter."""
    from nrptorch import sweep_kernel
    from nrptorch.sampler import SweepRandomness
    ref = DiagNormalReference(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64))

    def log_ref(x):  # broken for x > 5
        lp = ref.log_prob(x)
        return torch.where(x[:, 0] > 5, torch.full_like(lp, math.nan), lp)

    def loglik(x):  # target zero for x < -5
        return torch.where(x[:, 0] < -5, torch.full_like(x[:, 0], -math.inf), -0.5 * x[:, 0] ** 2)

    path = GeometricPath(log_ref, ref.sample, log_likelihood=loglik)
    s = NRPT(path, RandomWalkMH(0.1), n_temperatures=3, n_ladders=2, n_local_steps=0, dtype=F64,
             nonfinite="raise")
    st = s.initialize(torch.zeros(2, 3, 1, dtype=F64))
    P = s.pairs[parity].numel()
    lu = torch.full((2, P), -math.inf, dtype=F64)  # accept every finite swap
    good = sweep_kernel(path, s.explorer, st, SweepRandomness(
        parity, torch.tensor([[-6.0], [0.0]], dtype=F64), (), lu), s.pairs)
    d = good.diagnostics
    assert int(d.nonfinite_reference) == 0 and int(d.nonfinite_exchange) == 0
    assert good.score[0, 0] == -math.inf  # target-zero draw stays at the reference
    s._check_nonfinite(good)
    bad = sweep_kernel(path, s.explorer, st, SweepRandomness(
        parity, torch.tensor([[6.0], [0.0]], dtype=F64), (), lu), s.pairs)
    assert int(bad.diagnostics.nonfinite_reference) == 1
    assert int(bad.diagnostics.nonfinite_exchange) == (1 if parity == 0 else 0)
    assert bad.x[0, 0, 0] == 6.0 and torch.isfinite(bad.log_q[:, 1:]).all()
    with pytest.raises(NonFiniteError, match="reference"):
        s._check_nonfinite(bad)


def test_cpu_indexed_device_accepted(gauss):
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=3, n_ladders=2, device="cpu:0",
             dtype=F64)
    s.sample(s.initialize(), 2)


def test_list_x0_keeps_float64_precision(gauss):
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=2, n_ladders=1, dtype=F64)
    x0 = [[[1.0000000001] * gauss.D] * 2]
    assert s.initialize(x0).x[0, 0, 0].item() == 1.0000000001


def test_restore_detaches_graph_bearing_checkpoint(gauss):
    s = NRPT(gauss.path(), RandomWalkMH(0.5), n_temperatures=3, n_ladders=2, dtype=F64)
    ck = s.checkpoint(s.initialize())
    ck["state"]["betas"] = ck["state"]["betas"].clone().requires_grad_(True) * 1
    st = s.restore(ck)
    _no_graph(st.betas, s.betas, s.sample(st, 2).state.betas)
