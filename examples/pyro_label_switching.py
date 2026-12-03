"""NRPT vs NUTS on a Pyro mixture model with label switching (exact answer by symmetry).

Model: y_i ~ 0.5 N(mu_1, 1) + 0.5 N(mu_2, 1), mu_k ~ N(0, 10^2) i.i.d., 200 points drawn
with true means -2.5 and +2.5. The prior and likelihood are invariant under swapping the
labels, so the posterior puts exactly half its mass on mu_1 > mu_2. The two labellings are
separated by a deep valley (both means at the data mean), which local samplers do not cross
in practice at budgets like this one.

Measured: for every NUTS chain (pyro.infer.MCMC, one chain per seed) and every NRPT ladder,
the fraction of its draws with mu_1 > mu_2 (exact value 0.5). This is a demonstration of label
mixing, not an equal-budget efficiency benchmark: wall times are reported for information
(4 serial NUTS chains vs 8 batched NRPT ladders x 16 temperatures, CPU).

    .venv/bin/python examples/pyro_label_switching.py
Writes docs/figures/fig_pyro_label_switching.png and docs/results/pyro_label_switching.json.
"""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyro
import pyro.distributions as dist
import torch
from pyro.infer import MCMC, NUTS

from nrptorch.pyro import NRPTPyro

ROOT = Path(__file__).resolve().parents[1]
F64 = torch.float64
N_CHAINS, NUTS_WARM, NUTS_N = 4, 1000, 2000
NRPT_K, NRPT_B, NRPT_WARM, NRPT_N = 16, 8, 1000, 2000


def model(y):
    mu = pyro.sample("mu", dist.Normal(torch.zeros(2, dtype=F64), 10.0).to_event(1))
    mix = dist.MixtureSameFamily(dist.Categorical(torch.full((2,), 0.5, dtype=F64)),
                                 dist.Normal(mu, 1.0))
    with pyro.plate("data", len(y)):
        pyro.sample("obs", mix, obs=y)


def data(seed=0, n=200):
    g = torch.Generator().manual_seed(seed)
    z = torch.rand(n, generator=g, dtype=F64) < 0.5
    return torch.where(z, -2.5, 2.5) + torch.randn(n, generator=g, dtype=F64)


def run_nuts(y):
    chains, secs = [], []
    for seed in range(N_CHAINS):
        pyro.set_rng_seed(100 + seed)
        t0 = time.perf_counter()
        m = MCMC(NUTS(model), num_samples=NUTS_N, warmup_steps=NUTS_WARM, disable_progbar=True)
        m.run(y)
        secs.append(time.perf_counter() - t0)
        chains.append(m.get_samples()["mu"].numpy())  # (N, 2)
    return chains, sum(secs)


def run_nrpt(y):
    t0 = time.perf_counter()
    s = NRPTPyro(model, (y,), n_temperatures=NRPT_K, n_ladders=NRPT_B, seed=0)
    r = s.run(warmup=NRPT_WARM, n_sweeps=NRPT_N)
    secs = time.perf_counter() - t0
    mu = r.samples["mu"].numpy()  # (S, B, 2)
    return [mu[:, b] for b in range(mu.shape[1])], secs, r


def main():
    torch.set_num_threads(4)
    y = data()
    nuts, t_nuts = run_nuts(y)
    nrpt, t_nrpt, r = run_nrpt(y)
    frac = lambda c: float((c[:, 0] > c[:, 1]).mean())  # noqa: E731
    rec = dict(nuts_frac=[frac(c) for c in nuts], nrpt_frac=[frac(c) for c in nrpt],
               nuts_pooled=float(np.mean([frac(c) for c in nuts])),
               nrpt_pooled=float(np.mean([frac(c) for c in nrpt])),
               nuts_seconds=round(t_nuts, 1), nrpt_seconds=round(t_nrpt, 1),
               nrpt_round_trip_rate=r.diagnostics["round_trip_rate"],
               nrpt_barrier=r.diagnostics["barrier_estimate"],
               config=dict(nuts=dict(chains=N_CHAINS, warmup=NUTS_WARM, samples=NUTS_N),
                           nrpt=dict(K=NRPT_K, B=NRPT_B, warmup=NRPT_WARM, sweeps=NRPT_N)),
               torch=torch.__version__, pyro=pyro.__version__)
    print(json.dumps(rec, indent=1))
    (ROOT / "docs/results/pyro_label_switching.json").write_text(json.dumps(rec, indent=1) + "\n")

    INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
    C_NUTS, C_NRPT = "#eb6834", "#2a78d6"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    lim = (-4.2, 4.2)
    for ax, chains, col, title in ((axes[0], nuts, C_NUTS, f"NUTS, {N_CHAINS} chains"),
                                   (axes[1], nrpt, C_NRPT, f"NRPT, {NRPT_B} ladders")):
        pts = np.concatenate(chains)
        idx = np.random.default_rng(0).choice(len(pts), min(4000, len(pts)), replace=False)
        ax.scatter(pts[idx, 0], pts[idx, 1], s=4, color=col, alpha=0.35, lw=0)
        ax.plot(lim, lim, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("μ₁", color=INK)
        ax.set_ylabel("μ₂", color=INK)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    ax = axes[2]
    for i, (vals, col, name) in enumerate(((rec["nuts_frac"], C_NUTS, "NUTS chains"),
                                           (rec["nrpt_frac"], C_NRPT, "NRPT ladders"))):
        x = i + np.linspace(-0.18, 0.18, len(vals))
        ax.scatter(x, vals, s=60, color=col, edgecolor="white", lw=1.2, zorder=3)
    ax.axhline(0.5, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(1.45, 0.52, "exact 0.5", color=INK, fontsize=10, ha="right")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"NUTS chains\n{rec['nuts_seconds']:.0f} s total",
                        f"NRPT ladders\n{rec['nrpt_seconds']:.0f} s total"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.04, 1.04)
    ax.set_ylabel("fraction of draws with μ₁ > μ₂", color=INK)
    ax.set_title("Each chain / ladder", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    fig.tight_layout()
    out = ROOT / "docs/figures/fig_pyro_label_switching.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
