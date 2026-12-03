"""Round-trip rate vs number of temperatures (data: docs/results/lambda.jsonl, from
benchmarks/lambda_convergence.py).

Dots: measured round trips per sweep per ladder (median over 3 seeds, bar = min..max; 16 ladders
each). Dashed: the efficient-local-exploration formulas of Syed et al. (2022) for an
equal-rejection ladder with N = K - 1 edges and the setting's barrier Lambda: NRPT 1/(2 + 2E),
reversible 1/(2N + 2E), E = N r/(1 - r), r = Lambda/N (drawn for N >= 2 Lambda). Dotted: the NRPT limit 1/(2 + 2 Lambda), Lambda = mean barrier
estimate of the NRPT runs at the largest K.

    python docs/figures/make_lambda_figure.py
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
C = {"deo": "#2a78d6", "reversible": "#eb6834"}
MK = {"deo": "o", "reversible": "s"}
NAME = {"deo": "NRPT", "reversible": "reversible PT"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
TITLE = {"exact": "Ideal local moves (exact draws at each temperature)\n4-D Gaussian",
         "rwm": "Random-walk local moves (library default)\n2-D four-mode Gaussian mixture"}


def main():
    rows = [json.loads(l) for l in open(ROOT / "docs/results/lambda.jsonl")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, setting in zip(axes, ("exact", "rwm")):
        rs = [r for r in rows if r["setting"] == setting]
        kmax = max(r["K"] for r in rs)
        lam = float(np.mean([r["barrier"] for r in rs if r["K"] == kmax and r["exchange"] == "deo"]))
        tau, pred = defaultdict(list), defaultdict(list)
        for r in rs:
            tau[(r["exchange"], r["N"])].append(r["round_trip_rate"])
            pred[(r["exchange"], r["N"])].append(r["pred_deo" if r["exchange"] == "deo" else "pred_rev"])
        Ns = sorted({r["N"] for r in rs})
        lim = 1 / (2 + 2 * lam)
        ax.axhline(lim, color=C["deo"], lw=1, ls=":")
        ax.text(1.75, lim * 1.13, f"NRPT limit 1/(2+2Λ) = {lim:.3f}", color=C["deo"], fontsize=10)
        for ex in ("deo", "reversible"):
            x = [n for n in Ns if tau[(ex, n)]]
            v = [tau[(ex, n)] for n in x]
            nn = np.geomspace(2 * lam, max(Ns) * 1.2, 400)  # approximation needs r = Lambda/N well below 1
            e = nn * (lam / nn) / (1 - lam / nn)
            ax.plot(nn, 1 / (2 + 2 * e) if ex == "deo" else 1 / (2 * nn + 2 * e), color=C[ex], lw=1.5,
                    ls=(0, (4, 3)), alpha=0.9, zorder=2, label=f"{NAME[ex]}: theory")
            ax.errorbar(x, [median(t) for t in v],
                        yerr=[[median(t) - min(t) for t in v], [max(t) - median(t) for t in v]],
                        color=C[ex], marker=MK[ex], ms=7, lw=0, elinewidth=1.5, mec="white",
                        mew=1.2, label=f"{NAME[ex]}: measured", zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n + 1) for n in Ns])
        ax.set_xlabel("number of temperatures K", color=INK)
        ax.set_title(f"{TITLE[setting]}, Λ = {lam:.2f}", loc="left", fontsize=11.5, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK)
        ax.grid(color=GRID, lw=0.8, which="major")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("round trips per sweep (per ladder)", color=INK)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(x) for x in ("NRPT: measured", "NRPT: theory", "reversible PT: measured",
                                  "reversible PT: theory")]
    h, l = [h[i] for i in order], [l[i] for i in order]
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = ROOT / "docs/figures/fig_lambda.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
