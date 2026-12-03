"""CUDA checks for ensemble explorers, mixtures and Untempered (skipped without a GPU).

1. Cross-device equivalence: the same supplied randomness gives the same sweep on CPU and CUDA
   (float64, tolerance for last-bit differences of device math).
2. Product-law invariance from exact tempered draws, run on the GPU (float32 and float64).
3. Warmup + sampling + exact checkpoint resume on the GPU.
"""

import dataclasses

import pytest
import torch

from nrptorch import (HMC, MALA, NRPT, Cycle, DEMove, GeometricPath, Mixture, NRPTState, RandomWalkMH,
                      StretchMove, Untempered, UntemperedState, sweep_kernel)
from test_ensemble import CorrGauss, product_law_zmax, whiten_zmax

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]
F64 = torch.float64


def to(obj, device):
    """Move every tensor inside nested tuples/dicts/dataclass-free containers to ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to(v, device) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(to(v, device) for v in obj)
    if dataclasses.is_dataclass(obj):
        return dataclasses.replace(obj, **{f.name: to(getattr(obj, f.name), device)
                                           for f in dataclasses.fields(obj)})
    return obj


EXPLORERS = {
    "stretch": lambda: StretchMove(),
    "de": lambda: DEMove(),
    "de_mix": lambda: Mixture([(DEMove(gamma0=1.0, adapt=False), 0.3), (DEMove(), 0.7)]),
    "de_rwm_mix": lambda: Mixture([(DEMove(), 0.5), (RandomWalkMH(0.6), 0.5)]),
    "rwm_hmc_mix": lambda: Mixture([(RandomWalkMH(0.6), 0.5), (HMC(0.3, n_leapfrog=3), 0.5)]),
    "rwm_hmc_call": lambda: Mixture([(RandomWalkMH(0.6), 0.5), (HMC(0.3, n_leapfrog=3), 0.5)], select="call"),
    "stretch_mala_cycle": lambda: Cycle([StretchMove(), MALA(0.4)]),
}


def _kw(ex, W=8):
    return dict(ensemble_size=W) if getattr(ex, "ensemble", False) else {}


@pytest.mark.parametrize("name", list(EXPLORERS))
@pytest.mark.parametrize("grouped", [False, True])
def test_nrpt_sweep_cpu_cuda_agree(gauss, name, grouped):
    if grouped:
        ys = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=F64)
        path = GeometricPath(gauss.prior.log_prob, gauss.prior.sample, grouped=True,
                             log_likelihood=lambda x, g: (-0.5 * ((x - ys.to(x)[g]) / 0.5) ** 2).sum(-1))
        kw = dict(n_groups=2)
    else:
        path, kw = gauss.path(), {}
    ex = EXPLORERS[name]()
    mk = lambda dev: NRPT(path, ex, n_temperatures=4, n_ladders=32, n_local_steps=2, dtype=F64, seed=3,
                          device=dev, **kw, **_kw(ex))
    cpu, gpu = mk("cpu"), mk("cuda")
    st = cpu.initialize()
    stg = NRPTState.from_dict(st.to_dict(), device="cuda")  # the same state on the GPU
    moved = 0
    for _ in range(5):
        rand = cpu.draw_randomness(st)
        new = sweep_kernel(cpu.path, cpu.explorer, st, rand, cpu.pairs, cpu.W)
        newg = sweep_kernel(gpu.path, gpu.explorer, stg, to(rand, "cuda"), gpu.pairs, gpu.W)
        for a, b in ((new.x, newg.x), (new.log_q, newg.log_q), (new.score, newg.score)):
            torch.testing.assert_close(a, b.cpu(), rtol=1e-10, atol=1e-10)
        assert torch.equal(new.replica_id, newg.replica_id.cpu())
        for f in ("local_accepts", "edge_accepts", "component_local_accepts", "nonfinite_local"):
            assert torch.equal(getattr(new.diagnostics, f), getattr(newg.diagnostics, f).cpu()), f
        moved += int(new.diagnostics.local_accepts.sum() - st.diagnostics.local_accepts.sum())
        st, stg = new, newg
    assert moved > 0


@pytest.mark.parametrize("name", ["de", "de_mix", "rwm_hmc_mix", "stretch_mala_cycle"])
def test_untempered_sweep_cpu_cuda_agree(name):
    cg = CorrGauss()
    ex = EXPLORERS[name]()
    mk = lambda dev: Untempered(cg.path(), ex, n_chains=64, n_local_steps=2, dtype=F64, seed=5, device=dev,
                                **_kw(ex))
    cpu, gpu = mk("cpu"), mk("cuda")
    st = cpu.initialize()
    stg = UntemperedState.from_dict(st.to_dict(), device="cuda")
    for _ in range(5):
        rand = cpu.draw_randomness(st)
        st, stg = cpu.sweep_kernel(st, rand), gpu.sweep_kernel(stg, to(rand, "cuda"))
        torch.testing.assert_close(st.x, stg.x.cpu(), rtol=1e-10, atol=1e-10)
        assert torch.equal(st.diagnostics.local_accepts, stg.diagnostics.local_accepts.cpu())


@pytest.mark.parametrize("name", list(EXPLORERS))
@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_nrpt_product_law_on_cuda(gauss, name, dtype):
    B, K = 200000, 4
    ex = EXPLORERS[name]()
    s = NRPT(gauss.path(), ex, n_temperatures=K, n_ladders=B, dtype=dtype, seed=13, device="cuda", **_kw(ex))
    x0 = gauss.exact_draws(s.betas.cpu(), B, torch.Generator().manual_seed(7))
    st = s.initialize(x0)
    for _ in range(3):
        st = s.sweep(st)
    mus, vs = zip(*(gauss.tempered_moments(float(b)) for b in s.betas.cpu()))
    zmax = product_law_zmax(st.x.reshape(B, -1).double().cpu(), torch.cat(mus), torch.cat(vs))
    assert zmax < 5.0, zmax
    assert int(st.diagnostics.local_accepts.sum()) > 0.05 * int(st.diagnostics.local_attempts.sum())


@pytest.mark.parametrize("name", ["de", "de_mix", "rwm_hmc_mix"])
def test_untempered_target_on_cuda(name):
    cg = CorrGauss()
    C = 200000
    ex = EXPLORERS[name]()
    u = Untempered(cg.path(), ex, n_chains=C, dtype=torch.float32, seed=4, device="cuda", **_kw(ex))
    st = u.initialize(cg.draws(C, 11))
    for _ in range(3):
        st = u.sweep(st)
    assert whiten_zmax(st.x.double().cpu(), cg) < 5.0


@pytest.mark.parametrize("name", ["de_mix", "rwm_hmc_mix", "rwm_hmc_call"])
def test_cuda_warmup_sample_and_exact_resume(gauss, name, tmp_path):
    ex = EXPLORERS[name]()
    mk = lambda: NRPT(gauss.path(), ex, n_temperatures=6, n_ladders=64, dtype=torch.float32, seed=2,
                      device="cuda", **_kw(ex))
    s = mk()
    st, info = s.warmup(s.initialize(), 300, adapt_schedule=True, adapt_local=True)
    assert st.x.device.type == "cuda" and st.step_size.device.type == "cuda"
    full = s.sample(st, 40, thin=2)
    s = mk()
    st, _ = s.warmup(s.initialize(), 300, adapt_schedule=True, adapt_local=True)
    a = s.sample(st, 17, thin=2)
    torch.save(s.checkpoint(a.state), tmp_path / "c.pt")
    s2 = mk()
    b = s2.sample(s2.restore(torch.load(tmp_path / "c.pt")), 23, thin=2)
    assert torch.equal(torch.cat([a.samples, b.samples]).cpu(), full.samples.cpu())
    assert full.diagnostics["nonfinite_local"] == 0
