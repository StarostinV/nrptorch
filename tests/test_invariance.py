"""Product-law invariance: start from exact independent tempered draws, run
sweeps, check every slot's marginal moments and cross-slot independence."""

import math

import pytest
import torch

from nrptorch import NRPT, RandomWalkMH, sweep_kernel
from scalar_reference import scalar_sweep

F64 = torch.float64


def _sampler(model, K, B, L=1, exchange="deo", seed=0, step=0.6, device="cpu"):
    return NRPT(model.path(), RandomWalkMH(step), n_temperatures=K, n_ladders=B,
                n_local_steps=L, exchange=exchange, device=device, dtype=F64, seed=seed)


@pytest.mark.parametrize("K,L,n_sweeps", [(6, 1, 4), (5, 3, 3), (2, 1, 3)])
def test_product_law_preserved(gauss, K, L, n_sweeps):
    B = 40000
    s = _sampler(gauss, K, B, L=L, seed=11)
    x0 = gauss.exact_draws(s.betas, B, torch.Generator().manual_seed(7))
    st = s.initialize(x0)
    for _ in range(n_sweeps):
        st = s.sweep(st)
    x = st.x
    zmax = 0.0
    for k in range(K):
        m, v = gauss.tempered_moments(float(s.betas[k]))
        xm = x[:, k].mean(0)
        xv = x[:, k].var(0)
        zmax = max(zmax, float(((xm - m) / (v / B).sqrt()).abs().max()))
        zmax = max(zmax, float(((xv - v) / (v * math.sqrt(2.0 / B))).abs().max()))
        if k + 1 < K:
            c = torch.corrcoef(torch.stack([x[:, k, 0], x[:, k + 1, 0]]))[0, 1]
            zmax = max(zmax, abs(float(c)) * math.sqrt(B))
    # roughly 5K statistics at |z| < 4.5: family-wise false alarm ~1e-4
    assert zmax < 4.5, zmax
    # swaps must actually have happened for this to test the exchange
    assert int(st.diagnostics.edge_accepts.sum()) > 0.1 * B


def test_caches_consistent_with_positions(gauss):
    s = _sampler(gauss, 7, 64, L=2, seed=3)
    st = s.initialize()
    for _ in range(25):
        st = s.sweep(st)
    lq, sc = s.path.components(st.x.reshape(-1, gauss.D))
    torch.testing.assert_close(lq.view(64, 7), st.log_q)
    torch.testing.assert_close(sc.view(64, 7), st.score)
    # labels stay a permutation of 0..K-1 within each ladder
    assert (st.replica_id.sort(1).values == torch.arange(7)).all()
    # slot parameters unchanged
    assert torch.equal(st.betas, s.betas)


@pytest.mark.parametrize("K,L", [(2, 1), (5, 2), (6, 0)])
def test_vectorized_sweep_matches_scalar_reference(gauss, K, L):
    B = 5
    s = _sampler(gauss, K, B, L=L, seed=21)
    st = s.initialize()
    g = torch.Generator().manual_seed(4)
    st = st.replace(precond_diag=0.2 + torch.rand(K, gauss.D, generator=g, dtype=F64) * 3,
                    step_size=0.2 + torch.rand(K, generator=g, dtype=F64))
    for _ in range(4):
        rand = s.draw_randomness(st)
        ref = scalar_sweep(s.path, st, rand)
        new = sweep_kernel(s.path, s.explorer, st, rand, s.pairs)
        for a, b in zip((new.x, new.log_q, new.score, new.replica_id), ref):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        st = new.replace(parity=1 - st.parity)
