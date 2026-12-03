"""Scalar reference sweep: explicit Python loops over ladders, slots and pairs,
written without the vectorized kernels. Consumes the same SweepRandomness so
it must reproduce the vectorized sweep exactly (up to float rounding)."""

import math

import torch

NEG_INF = float("-inf")


def tempered(lq, s, beta):
    if lq == NEG_INF:
        return NEG_INF
    if beta == 0:
        return lq
    return lq + beta * s


def scalar_sweep(path, state, rand, local=None):
    """``local(st) -> (x, log_q, score)`` replaces the built-in RWM loop (``st`` is ``state``
    with the reference-refreshed positions and caches)."""
    B, K, D = state.x.shape
    x = state.x.clone()
    lq = state.log_q.clone()
    sc = state.score.clone()
    rid = state.replica_id.clone()
    G = state.betas.shape[0] if state.betas.dim() == 2 else 1

    def grp(b):  # group of ladder b (contiguous blocks of B/G ladders)
        return b // (B // G)

    def beta_(b, k):
        return float(state.betas[grp(b), k] if G > 1 else state.betas[k])

    def step_(b, k):
        return float(state.step_size[grp(b), k] if G > 1 else state.step_size[k])

    def pre_(b, k):
        return state.precond_diag[grp(b), k] if G > 1 else state.precond_diag[k]

    def comps(xrow, b):
        g = torch.tensor([grp(b)]) if getattr(path, "grouped", False) else None
        return path.components(xrow, g)
    # reference refresh
    for b in range(B):
        xb = rand.x_ref[b:b + 1]
        q, s = comps(xb, b)
        x[b, 0] = xb[0]
        lq[b, 0] = q[0]
        sc[b, 0] = s[0]
    if local is not None:
        x, lq, sc = local(state.replace(x=x, log_q=lq, score=sc))
    # local RWM, rows ordered (ladder, slot 1..K-1)
    for z, log_u in (rand.local if local is None else ()):
        for b in range(B):
            for k in range(1, K):
                row = b * (K - 1) + (k - 1)
                y = x[b, k] + step_(b, k) * pre_(b, k).sqrt() * z[row]
                qy, sy = comps(y[None], b)
                ell_x = tempered(float(lq[b, k]), float(sc[b, k]), beta_(b, k))
                ell_y = tempered(float(qy[0]), float(sy[0]), beta_(b, k))
                if math.isnan(ell_y) or ell_y == math.inf:
                    continue
                if float(log_u[row]) < min(0.0, ell_y - ell_x):
                    x[b, k] = y
                    lq[b, k] = qy[0]
                    sc[b, k] = sy[0]
    # exchange
    per_ladder = isinstance(rand.parity, torch.Tensor)
    for b in range(B):
        par = int(rand.parity[b]) if per_ladder else rand.parity
        lows = list(range(par, K - 1, 2))
        for p, i in enumerate(lows):
            u_col = i if per_ladder else p
            j = i + 1
            a = (beta_(b, j) - beta_(b, i)) * (float(sc[b, i]) - float(sc[b, j]))
            if math.isnan(a) or a == math.inf:
                continue
            if float(rand.log_u_exchange[b, u_col]) < min(0.0, a):
                for t in (x, lq, sc, rid):
                    tmp = t[b, i].clone()
                    t[b, i] = t[b, j]
                    t[b, j] = tmp
    return x, lq, sc, rid


def scalar_round_trips(label_sequences, K):
    """label_sequences: list over time of (label at slot 0, label at slot K-1)."""
    state = {}
    trips = 0
    for ref, tgt in label_sequences:
        if state.get(ref, 0) == 2:
            trips += 1
        state[ref] = 1
        if state.get(tgt, 0) == 1:
            state[tgt] = 2
    return trips


# --------------------------------------------------------------------------- ensemble moves
def _de_pairs_list(n):
    """torchemcee order: row-major strict lower triangle (i, j), i > j, then the reversed pairs."""
    lower = [(i, j) for i in range(n) for j in range(i)]
    return lower + [(j, i) for i, j in lower]


def scalar_ensemble_local(path, state, rand_list, W, move, a=2.0, gamma0=None, sigma=1e-5):
    """Ensemble local moves of one NRPT sweep, written as explicit loops over ensemble blocks,
    slots, halves and walkers. Operates on copies of state.x/log_q/score (slots 1..K-1);
    returns (x, log_q, score). ``move`` is "stretch" or "de"."""
    B, K, D = state.x.shape
    G = state.betas.shape[0] if state.betas.dim() == 2 else 1
    x, lq, sc = state.x.clone(), state.log_q.clone(), state.score.clone()
    E, S, h = B // W, K - 1, W // 2

    def grp(b):
        return b // (B // G)

    def beta_(b, k):
        return float(state.betas[grp(b), k] if G > 1 else state.betas[k])

    def step_(b, k):
        return float(state.step_size[grp(b), k] if G > 1 else state.step_size[k])

    def comps(xrow, b):
        g = torch.tensor([grp(b)]) if getattr(path, "grouped", False) else None
        return path.components(xrow[None], g)

    g0 = gamma0 if gamma0 is not None else 2.38 / math.sqrt(2 * D)
    pairs = _de_pairs_list(h)
    for rand in rand_list:
        for e in range(E):
            for s in range(S):
                u = e * S + s
                k_slot = s + 1
                ladders = [e * W + w for w in range(W)]
                for half in (0, 1):
                    labels = rand["labels"][u].tolist()
                    upd = [w for w in range(W) if labels[w] == half]
                    src = [w for w in range(W) if labels[w] != half]
                    c_pos = [x[ladders[w], k_slot].clone() for w in src]  # other half, held fixed
                    for i, w in enumerate(upd):
                        b = ladders[w]
                        xw = x[b, k_slot].clone()
                        if move == "stretch":
                            zz = ((a - 1.0) * float(rand["zz_u"][half, u, i]) + 1) ** 2.0 / a
                            c = c_pos[int(rand["rint"][half, u, i])]
                            y = c - (c - xw) * zz
                            log_f = (D - 1.0) * math.log(zz)
                        else:
                            pa, pb = pairs[int(rand["pair_idx"][half, u, i])]
                            gam = g0 * step_(b, k_slot) * (1 + sigma * float(rand["gamma_n"][half, u, i]))
                            y = xw + gam * (c_pos[pb] - c_pos[pa])
                            log_f = 0.0
                        qy, sy = comps(y, b)
                        ell_y = tempered(float(qy[0]), float(sy[0]), beta_(b, k_slot))
                        if math.isnan(ell_y) or ell_y == math.inf:
                            continue
                        ell_x = tempered(float(lq[b, k_slot]), float(sc[b, k_slot]), beta_(b, k_slot))
                        if log_f + ell_y - ell_x > float(rand["log_u"][half, u, i]):
                            x[b, k_slot] = y
                            lq[b, k_slot] = qy[0]
                            sc[b, k_slot] = sy[0]
    return x, lq, sc
