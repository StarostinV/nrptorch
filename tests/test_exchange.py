import math

import pytest
import torch

from nrptorch import (GeometricPath, deo_kernel, pair_lower_indices, permute_slots,
                      update_round_trips)
from scalar_reference import scalar_round_trips

F64 = torch.float64


@pytest.mark.parametrize("K", range(2, 12))
def test_pairs_cover_each_edge_once_per_cycle(K):
    seen = []
    for parity in (0, 1):
        lo = pair_lower_indices(K, parity).tolist()
        slots = [s for i in lo for s in (i, i + 1)]
        assert len(slots) == len(set(slots)), "pairs within a sweep must be disjoint"
        assert all(0 <= i < K - 1 for i in lo)
        seen += lo
    assert sorted(seen) == list(range(K - 1))
    if K == 2:
        assert pair_lower_indices(2, 1).numel() == 0


def _random_case(B, K, gen):
    betas = torch.cat([torch.zeros(1, dtype=F64),
                       torch.sort(torch.rand(K - 2, generator=gen, dtype=F64)).values,
                       torch.ones(1, dtype=F64)])
    lq = torch.randn(B, K, generator=gen, dtype=F64)
    sc = 3 * torch.randn(B, K, generator=gen, dtype=F64)
    return betas, lq, sc


def joint_log_density(betas, lq, sc):
    return GeometricPath.tempered(lq, sc, betas).sum(1)


@pytest.mark.parametrize("K", [2, 3, 6, 7])
@pytest.mark.parametrize("parity", [0, 1])
def test_cached_ratio_equals_joint_density_difference(K, parity):
    gen = torch.Generator().manual_seed(1)
    B = 50
    betas, lq, sc = _random_case(B, K, gen)
    lo = pair_lower_indices(K, parity)
    # accept every swap (log_u = -inf) and compare per-pair ratio against the
    # joint density of the single-pair swap
    for p, i in enumerate(lo.tolist()):
        j = i + 1
        lq2, sc2 = lq.clone(), sc.clone()
        lq2[:, [i, j]] = lq[:, [j, i]]
        sc2[:, [i, j]] = sc[:, [j, i]]
        full = joint_log_density(betas, lq2, sc2) - joint_log_density(betas, lq, sc)
        _, _, log_alpha, _ = deo_kernel(betas, sc, torch.full((B, lo.numel()), -math.inf, dtype=F64), lo)
        torch.testing.assert_close(log_alpha[:, p], full.clamp(max=0), rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("K", [2, 5, 8])
@pytest.mark.parametrize("parity", [0, 1])
def test_forced_swaps_and_rejections_permute_all_fields(K, parity):
    gen = torch.Generator().manual_seed(2)
    B, D = 4, 3
    betas, lq, sc = _random_case(B, K, gen)
    x = torch.randn(B, K, D, generator=gen, dtype=F64)
    rid = torch.arange(K).expand(B, K).clone()
    lo = pair_lower_indices(K, parity)
    P = lo.numel()
    # forced acceptance
    perm, acc, _, _ = deo_kernel(betas, sc, torch.full((B, P), -math.inf, dtype=F64), lo)
    assert acc.all()
    expected = torch.arange(K)
    for i in lo.tolist():
        expected[[i, i + 1]] = expected[[i + 1, i]]
    assert (perm == expected).all()
    for t in (x, lq, sc, rid):
        out = permute_slots(t, perm)
        assert torch.equal(out, t[:, expected])
    # forced rejection (log u = 0 never beats min(0, a))
    perm, acc, _, _ = deo_kernel(betas, sc, torch.zeros(B, P, dtype=F64), lo)
    assert not acc.any()
    assert (perm == torch.arange(K)).all()


def test_mixed_acceptance_matches_scalar_rule():
    gen = torch.Generator().manual_seed(3)
    B, K = 200, 9
    betas, lq, sc = _random_case(B, K, gen)
    for parity in (0, 1):
        lo = pair_lower_indices(K, parity)
        log_u = torch.log(torch.rand(B, lo.numel(), generator=gen, dtype=F64))
        perm, acc, _, _ = deo_kernel(betas, sc, log_u, lo)
        for b in range(B):
            exp = list(range(K))
            for p, i in enumerate(lo.tolist()):
                a = float((betas[i + 1] - betas[i]) * (sc[b, i] - sc[b, i + 1]))
                ok = float(log_u[b, p]) < min(0.0, a)
                assert bool(acc[b, p]) == ok
                if ok:
                    exp[i], exp[i + 1] = exp[i + 1], exp[i]
            assert perm[b].tolist() == exp


def test_reference_target_zero_state_is_rejected_without_nan():
    betas = torch.tensor([0.0, 0.5, 1.0], dtype=F64)
    lq = torch.tensor([[-1.0, -2.0, -3.0]], dtype=F64)
    sc = torch.tensor([[-math.inf, 0.3, 0.1]], dtype=F64)  # target-zero draw at beta=0
    # the beta=0 tempered density is finite and exact
    ell = GeometricPath.tempered(lq, sc, betas)
    assert ell[0, 0] == -1.0 and torch.isfinite(ell).all()
    lo = pair_lower_indices(3, 0)
    perm, acc, log_alpha, nonfinite = deo_kernel(betas, sc, torch.full((1, 1), -math.inf, dtype=F64), lo)
    assert not acc.any() and not nonfinite.any()
    assert log_alpha[0, 0] == -math.inf
    assert not torch.isnan(log_alpha).any()


def test_broken_invariant_is_rejected_and_flagged():
    betas = torch.tensor([0.0, 0.5, 1.0], dtype=F64)
    sc = torch.tensor([[0.0, math.nan, -math.inf]], dtype=F64)
    for parity in (0, 1):
        lo = pair_lower_indices(3, parity)
        _, acc, _, nonfinite = deo_kernel(betas, sc, torch.full((1, 1), -math.inf, dtype=F64), lo)
        assert not acc.any() and nonfinite.all()


def test_tempered_never_multiplies_zero_by_inf():
    lq = torch.tensor([-1.0, -math.inf, -2.0], dtype=F64)
    sc = torch.tensor([-math.inf, math.inf, math.nan], dtype=F64)
    out = GeometricPath.tempered(lq, sc, torch.tensor(0.0, dtype=F64))
    assert out.tolist()[:2] == [-1.0, -math.inf] and out[2] == -2.0


def test_round_trips_hand_constructed():
    K = 3
    # (label at slot 0, label at slot K-1) after each exchange, one ladder
    seq = [(0, 2), (1, 0), (0, 1), (2, 0), (0, 1), (1, 0), (1, 2), (0, 1)]
    # label 0: ref t0 -> tgt t1 -> ref t2 (trip); tgt t3 -> ref t4 (trip);
    #          tgt t5 -> ref t7 (trip)
    # label 1: ref t1 -> tgt t2 -> (tgt t4) -> ref t5 (trip); ref t6 without target
    # label 2: tgt t0 before any ref visit (partial, ignored); ref t3 -> tgt t6 (open)
    trip_state = torch.zeros(1, K, dtype=torch.int64)
    trips = torch.zeros(1, dtype=torch.int64)
    for ref, tgt in seq:
        rid = torch.tensor([[ref, 3 - ref - tgt, tgt]])
        trip_state, trips = update_round_trips(trip_state, trips, rid)
    assert int(trips) == scalar_round_trips(seq, K) == 4


def test_round_trips_random_sequences_match_scalar():
    gen = torch.Generator().manual_seed(5)
    for K in (2, 3, 5):
        B, T = 6, 200
        trip_state = torch.zeros(B, K, dtype=torch.int64)
        trips = torch.zeros(B, dtype=torch.int64)
        seqs = [[] for _ in range(B)]
        for _ in range(T):
            rid = torch.stack([torch.randperm(K, generator=gen) for _ in range(B)])
            trip_state, trips = update_round_trips(trip_state, trips, rid)
            for b in range(B):
                seqs[b].append((int(rid[b, 0]), int(rid[b, -1])))
        for b in range(B):
            assert int(trips[b]) == scalar_round_trips(seqs[b], K)


def test_masked_kernel_per_ladder_parity_matches_deo():
    from nrptorch.exchange import masked_exchange_kernel
    gen = torch.Generator().manual_seed(9)
    for K in (2, 3, 6, 7):
        B = 40
        betas, lq, sc = _random_case(B, K, gen)
        parity = torch.randint(2, (B,), generator=gen)
        log_u = torch.log(torch.rand(B, K - 1, generator=gen, dtype=F64))
        perm, acc, log_alpha, _, active = masked_exchange_kernel(betas, sc, log_u, parity)
        for p in (0, 1):
            rows = parity == p
            lo = pair_lower_indices(K, p)
            perm_d, acc_d, la_d, _ = deo_kernel(betas, sc[rows], log_u[rows][:, lo], lo)
            assert torch.equal(perm[rows], perm_d)
            assert torch.equal(acc[rows][:, lo], acc_d)
            assert not acc[rows][:, [i for i in range(K - 1) if i % 2 != p]].any()
        assert (active.sum(1) == torch.tensor([pair_lower_indices(K, int(p)).numel() for p in parity])).all()


def test_reversible_ladders_use_independent_parities():
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from conftest import GaussianModel
    from nrptorch import NRPT, RandomWalkMH
    s = NRPT(GaussianModel().path(), RandomWalkMH(0.5), n_temperatures=4, n_ladders=64,
             exchange="reversible", dtype=F64)
    rand = s.draw_randomness(s.initialize())
    assert isinstance(rand.parity, torch.Tensor) and rand.parity.shape == (64,)
    assert 0 < int(rand.parity.sum()) < 64
