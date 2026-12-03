"""Batched affine-invariant ensemble sampler (emcee stretch move), E independent
ensembles of W walkers each, e.g. one ensemble per dataset.

Algorithm = panpe `torchemcee.StretchMove` (itself emcee's red-blue stretch move):
per step, walkers are split at random into two halves of W/2; each half is
updated in turn against the other (current) half:
    y = c - (c - x) * Z,   Z = ((a - 1) U + 1)^2 / a,   U ~ U(0,1),
    accept iff (D - 1) log Z + log p(y) - log p(x) > log V,  V ~ U(0,1),
with c a uniformly chosen walker of the complementary half.

The step is a pure kernel of supplied random numbers. `draw_like_torchemcee`
draws them for E = 1 from the global torch RNG in exactly the order torchemcee
does, so the kernel can be checked for bitwise equality against torchemcee.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _split_order(labels: Tensor, k: int) -> Tensor:
    """(E,W) -> (E,W) indices: first the walkers with label k in ascending index
    order (boolean-mask order, as torchemcee), then the others in ascending order."""
    E, W = labels.shape
    key = (labels != k).long() * W + torch.arange(W, device=labels.device)
    return torch.argsort(key, dim=1)


@torch.no_grad()
def stretch_step(coords: Tensor, logp: Tensor, log_prob_fn, rand: dict, a: float = 2.0,
                 group: Tensor | None = None):
    """One stretch-move step for E ensembles.

    coords (E,W,D), logp (E,W); log_prob_fn(x (N,D), group (N,) or None) -> (N,).
    rand: labels (E,W) in {0,1} with W/2 of each; zz_u, rint, log_u each (2,E,W/2).
    group: (E,) target index of each ensemble (passed through to log_prob_fn).
    Returns coords, logp, accepted (E,W) bool, n_nonfinite (NaN / +inf proposal densities,
    rejected; -inf is a legitimate zero-density proposal and is not counted).
    """
    E, W, D = coords.shape
    h = W // 2
    coords = coords.clone()
    logp = logp.clone()
    accepted = torch.zeros(E, W, dtype=torch.bool, device=coords.device)
    n_bad = torch.zeros((), dtype=torch.int64, device=coords.device)
    for k in (0, 1):
        order = _split_order(rand["labels"], k)
        upd, src = order[:, :h], order[:, h:]
        s = torch.gather(coords, 1, upd[..., None].expand(E, h, D))
        c = torch.gather(coords, 1, src[..., None].expand(E, W - h, D))
        zz = ((a - 1.0) * rand["zz_u"][k] + 1) ** 2.0 / a  # (E,h)
        factors = (D - 1.0) * torch.log(zz)
        cr = torch.gather(c, 1, rand["rint"][k][..., None].expand(E, h, D))
        y = cr - (cr - s) * zz[..., None]
        g_rows = group.repeat_interleave(h) if group is not None else None
        lp_y = log_prob_fn(y.reshape(E * h, D), g_rows).view(E, h)
        bad = torch.isnan(lp_y) | (lp_y == float("inf"))
        n_bad = n_bad + bad.sum()
        lp_y = torch.where(bad, torch.full_like(lp_y, float("-inf")), lp_y)
        lp_x = torch.gather(logp, 1, upd)
        acc = (factors + lp_y - lp_x) > rand["log_u"][k]
        new_s = torch.where(acc[..., None], y, s)
        new_lp = torch.where(acc, lp_y, lp_x)
        coords.scatter_(1, upd[..., None].expand(E, h, D), new_s)
        logp.scatter_(1, upd, new_lp)
        accepted.scatter_(1, upd, acc)
    return coords, logp, accepted, n_bad


def draw(E: int, W: int, generator, device, dtype) -> dict:
    """Batched randomness: a uniformly random half/half split per ensemble."""
    if W % 2:
        raise ValueError("W must be even")
    h = W // 2
    perm = torch.argsort(torch.rand(E, W, generator=generator, device=device), dim=1)
    labels = (torch.arange(W, device=device) % 2)[perm]
    return dict(labels=labels,
                zz_u=torch.rand(2, E, h, generator=generator, device=device, dtype=dtype),
                rint=torch.randint(W - h, (2, E, h), generator=generator, device=device),
                log_u=torch.log(torch.rand(2, E, h, generator=generator, device=device, dtype=dtype)))


def draw_like_torchemcee(W: int, device, dtype) -> dict:
    """E = 1 randomness from the global RNG in torchemcee's order (for equivalence tests)."""
    h = W // 2
    labels = (torch.arange(W, device=device) % 2)[torch.randperm(W, device=device)]
    zz, ri, lu = [], [], []
    for _ in range(2):
        zz.append(torch.rand(h, device=device, dtype=dtype))
        ri.append(torch.randint(W - h, size=(h,), device=device))
        lu.append(torch.log(torch.rand(h, device=device, dtype=dtype)))
    return dict(labels=labels[None], zz_u=torch.stack(zz)[:, None], rint=torch.stack(ri)[:, None],
                log_u=torch.stack(lu)[:, None])


# --------------------------------------------------------------------- DE-MC
def _de_pairs(n: int, device) -> Tensor:
    """Ordered pairs (a, b), a != b, of n source walkers in torchemcee's order: (P, 2)."""
    rows, cols = torch.tril_indices(n, n, -1, device=device)
    return torch.stack([torch.cat([rows, cols]), torch.cat([cols, rows])], dim=1)


@torch.no_grad()
def de_step(coords: Tensor, logp: Tensor, log_prob_fn, rand: dict, g0: float | None = None,
            sigma: float = 1e-5, group: Tensor | None = None):
    """One differential-evolution step (panpe torchemcee DEMove / ter Braak DE-MC) for E
    ensembles: same red-blue split as stretch_step; for each updated walker x,
        y = x + gamma * (c_b - c_a),  gamma = g0 * (1 + sigma * n),  n ~ N(0, 1),
    with (a, b) a uniformly chosen ordered pair of distinct walkers of the other half;
    symmetric proposal, accept iff log p(y) - log p(x) > log V.
    rand: labels (E,W); pair_idx (2,E,W/2) in [0, h(h-1)); gamma_n (2,E,W/2); log_u (2,E,W/2);
    optional jump (E,) bool: for that ensemble and step the base step size is 1 instead of g0
    (ter Braak 2006 mode-jumping move: y = x + (c_b - c_a) can land a walker in the mode another
    walker occupies). The jump flag is drawn independently of the state, so the step is a
    state-independent mixture of two valid DE kernels.
    Returns coords, logp, accepted (E,W), n_nonfinite.
    """
    E, W, D = coords.shape
    h = W // 2
    if g0 is None:
        g0 = 2.38 / (2 * D) ** 0.5
    pairs = _de_pairs(W - h, coords.device)
    coords = coords.clone()
    logp = logp.clone()
    accepted = torch.zeros(E, W, dtype=torch.bool, device=coords.device)
    n_bad = torch.zeros((), dtype=torch.int64, device=coords.device)
    for k in (0, 1):
        order = _split_order(rand["labels"], k)
        upd, src = order[:, :h], order[:, h:]
        s = torch.gather(coords, 1, upd[..., None].expand(E, h, D))
        c = torch.gather(coords, 1, src[..., None].expand(E, W - h, D))
        pr = pairs[rand["pair_idx"][k]]  # (E,h,2)
        ca = torch.gather(c, 1, pr[..., 0:1].expand(E, h, D))
        cb = torch.gather(c, 1, pr[..., 1:2].expand(E, h, D))
        base = torch.full((E, 1), float(g0), dtype=coords.dtype, device=coords.device)
        if "jump" in rand:
            base = torch.where(rand["jump"][:, None], torch.ones_like(base), base)
        gamma = base * (1 + sigma * rand["gamma_n"][k])  # (E,h)
        y = s + gamma[..., None] * (cb - ca)
        g_rows = group.repeat_interleave(h) if group is not None else None
        lp_y = log_prob_fn(y.reshape(E * h, D), g_rows).view(E, h)
        bad = torch.isnan(lp_y) | (lp_y == float("inf"))
        n_bad = n_bad + bad.sum()
        lp_y = torch.where(bad, torch.full_like(lp_y, float("-inf")), lp_y)
        lp_x = torch.gather(logp, 1, upd)
        acc = (lp_y - lp_x) > rand["log_u"][k]
        coords.scatter_(1, upd[..., None].expand(E, h, D), torch.where(acc[..., None], y, s))
        logp.scatter_(1, upd, torch.where(acc, lp_y, lp_x))
        accepted.scatter_(1, upd, acc)
    return coords, logp, accepted, n_bad


def draw_de(E: int, W: int, generator, device, dtype, p_jump: float = 0.0) -> dict:
    """p_jump > 0: per ensemble and step, use the base step size 1 with probability p_jump
    (DE mixture move; ter Braak 2006 uses 0.1)."""
    if W % 2:
        raise ValueError("W must be even")
    h = W // 2
    perm = torch.argsort(torch.rand(E, W, generator=generator, device=device), dim=1)
    labels = (torch.arange(W, device=device) % 2)[perm]
    extra = {}
    if p_jump > 0:
        extra["jump"] = torch.rand(E, generator=generator, device=device) < p_jump
    return dict(labels=labels, **extra,
                pair_idx=torch.randint(h * (h - 1), (2, E, h), generator=generator, device=device),
                gamma_n=torch.randn(2, E, h, generator=generator, device=device, dtype=dtype),
                log_u=torch.log(torch.rand(2, E, h, generator=generator, device=device, dtype=dtype)))


def draw_de_like_torchemcee(W: int, device, dtype, jump: bool | None = None) -> dict:
    """E = 1, global RNG in torchemcee's DEMove order: randperm(W) for the split; per half
    randint(0, h(h-1), (h,)) and randn(h, 1) on the CPU (float32, then cast), then
    rand(h) on the device for the acceptance."""
    h = W // 2
    labels = (torch.arange(W, device=device) % 2)[torch.randperm(W, device=device)]
    pi, gn, lu = [], [], []
    for _ in range(2):
        pi.append(torch.randint(0, h * (h - 1), (h,)).to(device))
        gn.append(torch.randn(h, 1).to(device=device, dtype=dtype)[:, 0])
        lu.append(torch.log(torch.rand(h, device=device, dtype=dtype)))
    out = dict(labels=labels[None], pair_idx=torch.stack(pi)[:, None], gamma_n=torch.stack(gn)[:, None],
               log_u=torch.stack(lu)[:, None])
    if jump is not None:
        out["jump"] = torch.tensor([jump], device=device)
    return out
