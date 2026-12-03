"""Benchmark figures for the README (data: docs/results/*.jsonl).

Figure 1 (fig_mode_weights.png): mode-weight error per multimodal target and method.
    Two-mode targets (main suite): |w_hat - w| of the minority-mode indicator.
    Gaussian mixtures (gmm suite): TV = 0.5 * sum_m |w_hat_m - w_m| over components, with
    exact weights via E_p[r_m(X)] = w_m. For two modes the two definitions coincide.
    Marker = median over 3 seeds, bar = min..max. Equal target evaluations per sweep across
    methods (NRPT/RPT: B ladders x K temperatures; RWM: B*K chains).
Figure 2 (fig_throughput.png): steady-state time per sweep vs states per sweep (B*K) on the
    GPU (RTX 3060) and CPU, for a cheap 16-D Gaussian and a 3.2M-parameter MLP density.

    python docs/figures/make_benchmark_figures.py
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "docs" / "results"
OUT = ROOT / "docs" / "figures"

# validated categorical slots 1-3 (dataviz reference palette, light mode); shapes as secondary encoding
STYLE = {
    "nrpt": dict(color="#2a78d6", marker="o", label="NRPT (deterministic even-odd swaps)"),
    "rpt": dict(color="#eb6834", marker="s", label="Reversible PT (random parity)"),
    "rwm": dict(color="#1baf7a", marker="^", label="Untempered RWM, same budget"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"

NAMES = {
    "mix_sep_2": "2 modes, D=2",
    "mix_sep_10": "2 modes, D=10",
    "double_well_5": "double well, D=5",
    "mix_entropic_5": "narrow+wide modes, D=5",
    "gmm_d2_m4_s6": "GMM 4 comp., D=2, sep 6",
    "gmm_d2_m4_s10": "GMM 4 comp., D=2, sep 10",
    "gmm_d8_m4_s6": "GMM 4 comp., D=8, sep 6",
    "gmm_d8_m4_s10": "GMM 4 comp., D=8, sep 10",
    "gmm_d16_m8_s6": "GMM 8 comp., D=16, sep 6",
    "gmm_d16_m8_s10": "GMM 8 comp., D=16, sep 10",
    "gmm_d32_m4_s6": "GMM 4 comp., D=32, sep 6",
    "gmm_d32_m4_s10": "GMM 4 comp., D=32, sep 10",
}
ORDER = list(NAMES)


def load(name):
    return [json.loads(l) for l in open(RES / name) if '"status": "ok"' in l]


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_mode_weights():
    rows = load("main.jsonl") + load("gmm.jsonl")
    err = defaultdict(list)
    for r in rows:
        if r["target"] not in NAMES:
            continue
        e = r.get("gmm_tv", r.get("w_err"))
        if e is not None:
            err[(r["target"], r.get("init", "reference"), r["method"])].append(max(e, 1e-4))
    targets = [t for t in ORDER if any(k[0] == t for k in err)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.48 * len(targets) + 2.2), sharey=True)
    for ax, init, title in zip(axes, ("reference", "missed"),
                               ("Chains start from the reference (overdispersed)",
                                "All chains start in one mode")):
        style_axes(ax)
        for i, t in enumerate(targets):
            y = len(targets) - 1 - i
            for j, m in enumerate(("nrpt", "rpt", "rwm")):
                v = err.get((t, init, m))
                if not v:
                    continue
                yy = y + (1 - j) * 0.22
                st = STYLE[m]
                ax.plot([min(v), max(v)], [yy, yy], color=st["color"], linewidth=2, solid_capstyle="round")
                ax.plot([median(v)], [yy], linestyle="none", marker=st["marker"], markersize=8,
                        color=st["color"], markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xscale("log")
        ax.set_xlim(8e-5, 1.0)
        ax.axvline(0.05, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(0.05, len(targets) - 0.35, " 0.05", color=MUTED, fontsize=9, va="bottom")
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.set_xlabel("mode-weight error (total variation), log scale", fontsize=11, color=INK)
    axes[0].set_yticks(range(len(targets)))
    axes[0].set_yticklabels([NAMES[t] for t in reversed(targets)], fontsize=10.5)
    handles = [Line2D([], [], color=s["color"], marker=s["marker"], markersize=8, linewidth=2,
                      markeredgecolor="white", label=s["label"]) for s in STYLE.values()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.55, 0.995))
    fig.suptitle("Error in the estimated mode weights (median and range over 3 seeds; lower is better)",
                 x=0.01, ha="left", y=0.958, fontsize=13, color=INK)
    fig.text(0.01, 0.005, "Two-mode targets: K=32 temperatures x 16 ladders; GMMs: K=128 x 16. RWM gets "
             "B*K chains (equal density evaluations per sweep). 4096 warmup + 8192 sweeps. "
             "Errors below 1e-4 drawn at 1e-4.",
             fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.935))
    fig.savefig(OUT / "fig_mode_weights.png", dpi=150, facecolor="white")
    plt.close(fig)


def fig_throughput():
    rows = load("throughput.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    tcol = {"cuda": "#2a78d6", "cpu": "#eb6834"}
    tmark = {"cuda": "o", "cpu": "s"}
    for ax, tgt, title in zip(axes, ("gauss_iso_16", "mlp_16"),
                              ("Cheap density (16-D Gaussian)", "Neural density (MLP, 3.2M parameters)")):
        style_axes(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for dev in ("cuda", "cpu"):
            pts = sorted((r["K"] * r["B"], 1e3 * r["sec_per_sweep"]) for r in rows
                         if r["target"] == tgt and r["device"] == dev)
            if not pts:
                continue
            best = {}
            for n, t in pts:  # several (K, B) give the same B*K: keep the median time
                best.setdefault(n, []).append(t)
            xs = sorted(best)
            ys = [median(best[x]) for x in xs]
            ax.plot(xs, ys, color=tcol[dev], marker=tmark[dev], markersize=7, linewidth=2,
                    markeredgecolor="white", label={"cuda": "GPU (RTX 3060)", "cpu": "CPU"}[dev])
            ax.annotate({"cuda": "GPU", "cpu": "CPU"}[dev], (xs[-1], ys[-1]), xytext=(6, 0),
                        textcoords="offset points", color=INK, fontsize=10, va="center")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.set_xlabel("states per sweep (ladders x temperatures)", fontsize=11, color=INK)
    axes[0].set_ylabel("time per sweep (ms)", fontsize=11, color=INK)
    axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    fig.suptitle("GPU sweep time is flat until the density saturates the device: cheap density - CPU "
                 "still faster at these sizes; neural density - GPU ~17x faster at 2,048 states",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig_throughput.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_mode_weights()
    fig_throughput()
