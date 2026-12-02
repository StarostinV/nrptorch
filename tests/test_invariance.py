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


@pytest.mark.parametrize("K,L,n_sweeps,exchange", [(6, 1, 4, "deo"), (5, 3, 3, "deo"),
                                                   (2, 1, 3, "deo"), (6, 1, 4, "reversible")])
def test_product_law_preserved(gauss, K, L, n_sweeps, exchange):
    B = 40000
    s = _sampler(gauss, K, B, L=L, seed=11, exchange=exchange)
    x0 = gauss.exact_draws(s.betas, B, torch.Generator().manual_seed(7))
    st = s.initialize(x0)
    for _ in range(n_sweeps):
        st = s.sweep(st)
    D = gauss.D
    mus, vs = zip(*(gauss.tempered_moments(float(b)) for b in s.betas))
    mu = torch.cat(mus)  # (K*D,)
    sig = torch.diag(torch.cat(vs))  # product law: block-diagonal, here fully diagonal
    flat = st.x.reshape(B, K * D)
    zm = (flat.mean(0) - mu) / (sig.diagonal() / B).sqrt()
    c = flat - mu
    cov = c.T @ c / B
    # Gaussian sampling sd of a second moment: sqrt((S_ii S_jj + S_ij^2) / B)
    sd = ((torch.outer(sig.diagonal(), sig.diagonal()) + sig ** 2) / B).sqrt()
    zc = (cov - sig) / sd
    # fourth moments (higher-order dependence) per coordinate: E z^4 = 3, var 96/B
    zz = c / sig.diagonal().sqrt()
    z4 = ((zz ** 4).mean(0) - 3) / math.sqrt(96 / B)
    # ~ (KD)^2/2 + 2KD statistics; |z| < 5 keeps the family-wise false alarm < 1e-4
    # mixed fourth moments E[z_i^2 z_j^2] = 1 for i != j under independence (var 8/B)
    m22 = (zz ** 2).T @ (zz ** 2) / B
    off = ~torch.eye(K * D, dtype=torch.bool)
    z22 = (m22[off] - 1) / math.sqrt(8 / B)
    zmax = max(float(zm.abs().max()), float(zc.triu().abs().max()), float(z4.abs().max()),
               float(z22.abs().max()))
    assert zmax < 5.0, zmax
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


@pytest.mark.parametrize("K,L,exchange", [(2, 1, "deo"), (5, 2, "deo"), (6, 0, "deo"),
                                          (2, 1, "reversible"), (7, 1, "reversible")])
def test_vectorized_sweep_matches_scalar_reference(gauss, K, L, exchange):
    B = 5
    s = _sampler(gauss, K, B, L=L, seed=21, exchange=exchange)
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
        assert new.parity == (1 - st.parity if exchange == "deo" else st.parity)
        st = new
