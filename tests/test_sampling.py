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
