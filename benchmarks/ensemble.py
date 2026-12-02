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
