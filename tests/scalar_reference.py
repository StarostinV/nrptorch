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


def scalar_sweep(path, state, rand):
    B, K, D = state.x.shape
    x = state.x.clone()
    lq = state.log_q.clone()
    sc = state.score.clone()
    rid = state.replica_id.clone()
    betas = [float(b) for b in state.betas]
    step = [float(s) for s in state.step_size]
    pre = state.precond_diag
    # reference refresh
    for b in range(B):
        xb = rand.x_ref[b:b + 1]
        q, s = path.components(xb)
        x[b, 0] = xb[0]
        lq[b, 0] = q[0]
        sc[b, 0] = s[0]
    # local RWM, rows ordered (ladder, slot 1..K-1)
    for z, log_u in rand.local:
        for b in range(B):
            for k in range(1, K):
                row = b * (K - 1) + (k - 1)
                y = x[b, k] + step[k] * pre[k].sqrt() * z[row]
                qy, sy = path.components(y[None])
                ell_x = tempered(float(lq[b, k]), float(sc[b, k]), betas[k])
                ell_y = tempered(float(qy[0]), float(sy[0]), betas[k])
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
            a = (betas[j] - betas[i]) * (float(sc[b, i]) - float(sc[b, j]))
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
