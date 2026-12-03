"""Log-evidence estimators against the analytic truth (data: docs/results/evidence.jsonl, from
benchmarks/evidence_benchmark.py).

fig_evidence.png: one panel per target; x = number of temperatures K, y = RMSE of log Z over 20
seeds (log scale). Solid: random-walk explorer; dashed: exact tempered draws (conjugate Gaussian
targets only). Estimators that are not finite on a target (TI under support mismatch, reverse
stepping stone undefined there) are omitted from that panel and noted in it.
Also prints a table per target / explorer / K / estimator: bias, RMSE, coverage of
|estimate - truth| <= 2 MCSE, and the fraction of finite estimates.

    python docs/figures/make_evidence_figure.py
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
EST = {  # validated categorical slots, marker shapes as secondary encoding
    "ss": ("stepping stone", "#2a78d6", "o"),
    "ss_reverse": ("reverse stepping stone", "#1baf7a", "^"),
    "ti": ("thermodynamic integration", "#eb6834", "s"),
    "ti_corrected": ("corrected TI", "#e87ba4", "D"),
}
TITLES = {"gauss_D4": "Gaussian, D = 4", "gauss_D16": "Gaussian, D = 16", "gauss_D64": "Gaussian, D = 64",
          "grouped_D4": "2 datasets, 1 run, D = 4", "mix2_D4": "2-mode likelihood, D = 4",
          "mix4_D4": "4-mode likelihood, D = 4", "trunc_D4": "zero likelihood region, D = 4"}


def load():
    return [json.loads(l) for l in open(ROOT / "docs/results/evidence.jsonl")]


def table(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["target"], r["explorer"], r["K"])].append(r)
    out = {}
    for key, rs in cells.items():
        for m in EST:
            err = np.array([r[m] - r["truth"] for r in rs], dtype=float)
            se = np.array([r["mcse_" + m] for r in rs], dtype=float)
            fin = np.isfinite(err)
            if not fin.any():
                out[key + (m,)] = dict(n=len(rs), finite=0.0)
                continue
            e = err[fin]
            cov = np.isfinite(se[fin]) & (np.abs(e) <= 2 * se[fin])
            out[key + (m,)] = dict(n=len(rs), finite=float(fin.mean()), bias=float(e.mean()),
                                   rmse=float(np.sqrt((e ** 2).mean())), coverage=float(cov.mean()),
                                   round_trip_rate=float(np.median([r["round_trip_rate"] for r in rs])))
    return out


def main():
    rows = load()
    tab = table(rows)
    targets = [t for t in TITLES if any(k[0] == t for k in tab)]
    Ks = sorted({k[2] for k in tab})
    print(f"{'target':12s} {'expl':5s} {'K':>3s} {'estimator':13s} {'bias':>9s} {'rmse':>8s} {'cov2se':>7s} {'finite':>6s} {'rt':>6s}")
    for (t, ex, K, m), v in sorted(tab.items()):
        if v["finite"] == 0:
            print(f"{t:12s} {ex:5s} {K:3d} {m:13s} {'not finite':>9s}")
            continue
        print(f"{t:12s} {ex:5s} {K:3d} {m:13s} {v['bias']:9.4f} {v['rmse']:8.4f} {v['coverage']:7.2f} "
              f"{v['finite']:6.2f} {v['round_trip_rate']:6.3f}")
    ncol = 4
    nrow = math.ceil(len(targets) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4.0 * nrow), squeeze=False)
    for ax in axes.flat[len(targets):]:
        ax.axis("off")
    for ax, t in zip(axes.flat, targets):
        missing = []
        for m, (label, col, mk) in EST.items():
            for ex, ls, lw in (("rwm", "-", 2.0), ("exact", (0, (4, 3)), 1.4)):
                pts = [(K, tab[(t, ex, K, m)]) for K in Ks if (t, ex, K, m) in tab]
                if not pts:
                    continue
                good = [(K, v["rmse"]) for K, v in pts if v["finite"] == 1.0]
                if not good:
                    if ex == "rwm":
                        missing.append(label)
                    continue
                ax.plot([k for k, _ in good], [max(r, 1e-4) for _, r in good], color=col, ls=ls, lw=lw,
                        marker=mk, ms=6 if ex == "rwm" else 4, mec="white", mew=1)
        if missing:
            ax.text(0.03, 0.04, "not finite here:\n" + "\n".join(missing), transform=ax.transAxes,
                    fontsize=8.5, color=MUTED, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()  # at least two decades, so a flat line stays flat
        mid = math.sqrt(lo * hi)
        if hi / lo < 100:
            ax.set_ylim(mid / 10, mid * 10)
        from matplotlib.ticker import LogLocator, NullFormatter
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(Ks)
        ax.set_xticklabels([str(k) for k in Ks])
        ax.set_title(TITLES[t], loc="left", fontsize=11, color=INK)
        ax.grid(color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE of log Z (20 seeds)", color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("number of temperatures K", color=INK)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=mk, lw=2, mec="white", label=l) for l, c, mk in EST.values()]
    handles += [Line2D([], [], color=MUTED, lw=2, label="random-walk moves"),
                Line2D([], [], color=MUTED, lw=1.4, ls=(0, (4, 3)), label="exact tempered draws")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = ROOT / "docs/figures/fig_evidence.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
