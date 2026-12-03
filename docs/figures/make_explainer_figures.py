"""Explainer figures for the README and docs (concepts).

fig_tempering.png: the tempered densities pi_beta ∝ q^(1-beta) p^beta between a broad
    reference q = N(0, 4^2) and a bimodal target p = 0.3 N(-3, 0.5^2) + 0.7 N(3, 0.5^2), on a
    grid (exact, numerically normalized). Hot (small beta) distributions are flat enough to move
    between the modes; the cold one (beta = 1) is the target.
fig_index_paths.png: temperature index of three replicas over 300 sweeps in one NRPT ladder and
    one reversible-PT ladder on the same target (K = 16, adapted ladder, random-walk moves with
    4 local steps per sweep, same seed). With deterministic even/odd swaps a replica keeps moving
    in one direction until a swap is rejected; with a random parity each sweep its index performs
    a random walk.

    python docs/figures/make_explainer_figures.py
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from nrptorch import NRPT, AdaptationConfig, DiagNormalReference, GeometricPath, RandomWalkMH

OUT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
C_NRPT, C_RPT = "#2a78d6", "#eb6834"
F64 = torch.float64
W, MU, SD, REF = (0.3, 0.7), (-3.0, 3.0), 0.5, 4.0


def log_p(x):  # (N, 1) -> (N,)
    comps = [math.log(w) - 0.5 * ((x[:, 0] - m) / SD) ** 2 - math.log(SD * math.sqrt(2 * math.pi))
             for w, m in zip(W, MU)]
    return torch.logsumexp(torch.stack(comps, 1), 1)


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def fig_tempering():
    x = torch.linspace(-8, 8, 2001, dtype=F64)[:, None]
    lq = -0.5 * (x[:, 0] / REF) ** 2
    lp = log_p(x)
    betas = [0.0, 0.02, 0.1, 0.3, 1.0]
    shades = ["#bcd6f2", "#8db9e8", "#5b9ae0", "#2a78d6", "#14498c"]  # one hue, light -> dark
    fig, axes = plt.subplots(len(betas), 1, figsize=(6.4, 4.6), sharex=True)
    for ax, b, c in zip(axes, betas, shades):
        ld = (1 - b) * lq + b * lp
        d = torch.exp(ld - ld.max())
        d = d / (d.sum() * (x[1, 0] - x[0, 0]))
        ax.fill_between(x[:, 0], d, color=c, lw=0)
        ax.plot(x[:, 0], d, color=c if b < 1 else INK, lw=1.2)
        ax.set_yticks([])
        style(ax)
        label = "β = 0  (reference)" if b == 0 else ("β = 1  (target)" if b == 1 else f"β = {b:g}")
        ax.text(-8.2, float(d.max()) * 0.45, label, ha="right", va="center", color=INK, fontsize=10)
    axes[-1].set_xlabel("x", color=INK)
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False)
    fig.tight_layout(h_pad=0.2)
    fig.subplots_adjust(left=0.24)
    fig.savefig(OUT / "fig_tempering.png", dpi=150, facecolor="white")
    plt.close(fig)


def index_paths(exchange, K=16, n=300, labels=(0, 5, 10)):
    ref = DiagNormalReference(torch.zeros(1, dtype=F64), torch.full((1,), REF, dtype=F64))
    path = GeometricPath(ref.log_prob, ref.sample, log_target=log_p)
    s = NRPT(path, RandomWalkMH(1.0), n_temperatures=K, n_ladders=8, n_local_steps=4,
             exchange=exchange, dtype=F64, seed=3)
    st, _ = s.warmup(s.initialize(), 2048, adaptation=AdaptationConfig())
    pos = np.zeros((n, len(labels)), dtype=int)
    trips0 = int(st.diagnostics.round_trips[0])
    for t in range(n):
        st = s.sweep(st)
        rid = st.replica_id[0]
        for j, lab in enumerate(labels):
            pos[t, j] = int((rid == lab).nonzero()[0, 0])
    return pos, int(st.diagnostics.round_trips[0]) - trips0


def fig_index_paths(K=16):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, ex, col, title in ((axes[0], "deo", C_NRPT, "NRPT: deterministic even/odd swaps"),
                               (axes[1], "reversible", C_RPT, "Reversible PT: random swap parity")):
        pos, trips = index_paths(ex, K)
        for j in range(pos.shape[1]):
            ax.step(np.arange(len(pos)), pos[:, j], where="post", color=col,
                    lw=2.0 if j == 0 else 1.0, alpha=1.0 if j == 0 else 0.35)
        ax.set_title(f"{title}\n{trips} completed round trips in this ladder", loc="left",
                     color=INK, fontsize=11)
        ax.set_xlabel("sweep", color=INK)
        ax.set_yticks([0, K - 1])
        ax.set_yticklabels(["reference", "target"])
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    axes[0].set_ylabel("temperature of the replica", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_index_paths.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(4)
    fig_tempering()
    fig_index_paths()
    print(OUT / "fig_tempering.png", OUT / "fig_index_paths.png")
