"""Explanatory GIF: nonreversible vs reversible parallel tempering on a 2-D Gaussian mixture.

NRPT and reversible PT (RPT) differ ONLY in the swap schedule (alternating even/odd
pairs vs a random parity each sweep, independently per ladder): same 32 temperatures,
same adaptive warmup, same local random-walk moves, same budget. Untempered random-walk
Metropolis (256 chains = the same density evaluations per sweep) is shown as a line.
Every chain and every temperature slot starts inside the same single mode, the largest
of four, at frame 0: each method is first tuned in a separate pilot run (adaptive warmup:
ladder, step sizes, preconditioner), then restarted from that single mode with the tuned
settings frozen, so the animation shows the whole run from the common start. Target: benchmarks.targets.gmm(D=2, M=4, sep=10, seed=2007) - the benchmark's
mixture family (random full covariances, unequal weights, modes >= 10 Mahalanobis units
apart); this seed was picked for a roughly square layout among the draws with aspect
> 0.6, and all three such draws checked show the same gap.

Panels: draws on the true density (NRPT | RPT); estimated vs true mode weights as bars
under each; error of the weights (total variation) against sweeps for all three methods.
Seed check (4 seeds for pilot and run, 1200 sweeps from the common start), TV median [range]:
NRPT 0.09 [0.057, 0.108], RPT 0.34 [0.31, 0.38], untempered RWM 0.55 (never leaves the start
mode). At 600 sweeps: NRPT 0.16 [0.13, 0.18], RPT 0.47 [0.43, 0.51]. (Earlier versions animated
only the 600 sweeps after warmup, by which time NRPT had already spread over the modes.)
Weights are estimated as the running mean of the exact responsibilities r_m(x), so
that E_p[r_m] = w_m.

Run (CPU only, float64, fixed seeds, ~1 min):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python docs/figures/make_animation.py
Writes nrpt_gmm2d.gif (README), nrpt_gmm2d.mp4 (H.264, high resolution, for sharing;
needs `pip install imageio-ffmpeg`) and nrpt_gmm2d_still.png next to this script.
"""
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import targets as T  # noqa: E402

from nrptorch import NRPT, DiagNormalReference, GeometricPath, RandomWalkMH  # noqa: E402
from nrptorch.explorers import rwm_kernel  # noqa: E402

N_FRAMES, SPF, FPS = 150, 8, 12           # 1200 sweeps shown
WARM, K, B, KEEP = 600, 32, 8, 2000       # warmup sweeps (all methods), temperatures, ladders, dots kept
F64 = torch.float64
# validated palette slots 1-3; untempered RWM only appears as a line
C_NRPT, C_RPT, C_RWM, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#6b6a65"

t = T.gmm(2, 4, 10, seed=2007)
w_true = t.truth["weights"].numpy()
mu = t.truth["mu"].numpy()
M = len(w_true)
n_sw = N_FRAMES * SPF
ref = DiagNormalReference(torch.zeros(2, dtype=F64), t.ref_scale)
path = GeometricPath(ref.log_prob, ref.sample, log_target=t.log_prob)


def run_pt(exchange):
    """Tune in a pilot run, then restart: every slot of every ladder starts in the largest mode
    at frame 0 with the pilot's frozen ladder, step sizes and preconditioner.
    Returns cold draws (n_sw, B, 2)."""
    g = torch.Generator().manual_seed(7)
    pilot = NRPT(path, RandomWalkMH(0.5), n_temperatures=K, n_ladders=B, exchange=exchange, dtype=F64, seed=0)
    tuned, _ = pilot.warmup(pilot.initialize(t.start_sample(B * K, g).view(B, K, 2)), WARM,
                            adapt_schedule=True, adapt_local=True)
    s = NRPT(path, RandomWalkMH(0.5), betas=tuned.betas, n_ladders=B, exchange=exchange, dtype=F64, seed=1)
    st = s.initialize(t.start_sample(B * K, g).view(B, K, 2))
    st = st.replace(step_size=tuned.step_size.clone(), precond_diag=tuned.precond_diag.clone())
    cold = np.zeros((n_sw, B, 2))
    for i in range(n_sw):
        st = s.sweep(st)
        cold[i] = st.x[:, -1].numpy()
    return cold


cold_n, cold_r = run_pt("deo"), run_pt("reversible")

# ---------------- untempered RWM, same evaluations per sweep (B*K chains), same start ----------------
N = B * K
gen = torch.Generator().manual_seed(7)


class _Target:  # untempered: the "path" is just the target (beta = 1)
    def components(self, y, group=None):
        return t.log_prob(y), torch.zeros(len(y), dtype=F64)

    def tempered(self, lq, sc, beta):
        return lq


rp = _Target()
x = t.start_sample(N, gen)
lq = t.log_prob(x)
zero, one, pd = torch.zeros(N, dtype=F64), torch.ones(N, dtype=F64), torch.ones(N, 2, dtype=F64)


def rwm_step(x, lq, step):
    z = torch.randn(N, 2, generator=gen, dtype=F64)
    lu = torch.log(torch.rand(N, generator=gen, dtype=F64))
    x, lq, _, acc, _ = rwm_kernel(rp, x, lq, zero, one, torch.full((N,), step, dtype=F64), pd, z, lu)
    return x, lq, float(acc.double().mean())


ls = np.log(0.5)
for i in range(WARM):  # Robbins-Monro on the log step towards 0.234 acceptance
    x, lq, a = rwm_step(x, lq, np.exp(ls))
    ls += (a - 0.234) / (i + 1) ** 0.6
x = t.start_sample(N, gen)  # restart in the largest mode with the tuned step (as for PT)
lq = t.log_prob(x)
rw = np.zeros((n_sw, N, 2))
for i in range(n_sw):
    x, lq, _ = rwm_step(x, lq, np.exp(ls))
    rw[i] = x.numpy()


# ---------------- running weights and their error ----------------
def running(draws):  # draws (n_sw, chains, 2) -> running mean responsibilities (n_sw, M)
    r = t.responsibilities(torch.tensor(draws.reshape(-1, 2))).numpy().reshape(n_sw, -1, M).mean(1)
    return np.cumsum(r, 0) / np.arange(1, n_sw + 1)[:, None]


w_n, w_r, w_w = running(cold_n), running(cold_r), running(rw)
tv = {k: 0.5 * np.abs(v - w_true).sum(1) for k, v in (("n", w_n), ("r", w_r), ("w", w_w))}
print("final weights NRPT", w_n[-1].round(3), "RPT", w_r[-1].round(3), "RWM", w_w[-1].round(3),
      "true", w_true.round(3))
print("final TV NRPT %.3f RPT %.3f RWM %.3f" % (tv["n"][-1], tv["r"][-1], tv["w"][-1]))

# ---------------- figure ----------------
plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
pad = 0.10 * float((mu.max(0) - mu.min(0)).max())  # 10 % margin around the modes
lo, hi = mu.min(0) - pad, mu.max(0) + pad
gx, gy = np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300)
GX, GY = np.meshgrid(gx, gy)
dens = t.log_prob(torch.tensor(np.stack([GX.ravel(), GY.ravel()], 1))).exp().numpy().reshape(GX.shape)
levels = dens.max() * np.logspace(-3.5, -0.05, 8)
order = np.argsort(-w_true)  # bars sorted by true weight
start_mode = int(np.argmax(w_true))

fig = plt.figure(figsize=(17, 6.8), facecolor="white")
gs = fig.add_gridspec(2, 3, left=0.055, right=0.975, top=0.93, bottom=0.09, hspace=0.18, wspace=0.24,
                      height_ratios=[2.0, 1], width_ratios=[1.15, 1.15, 1])
ax_s = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
ax_b = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
ax_e = fig.add_subplot(gs[:, 2])
dots, cur, bars = [], [], []
for j, (a, ab, col, name) in enumerate(zip(ax_s, ax_b, (C_NRPT, C_RPT),
                                           ("Nonreversible PT (alternating swaps)",
                                            "Reversible PT (random swaps)"))):
    a.contour(GX, GY, dens, levels=levels, colors="#b9b8b1", linewidths=0.8)
    a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    a.set_title(name, loc="left", color=INK, fontweight="bold" if j == 0 else "normal")
    a.annotate("start", mu[start_mode], xytext=(34, 18), textcoords="offset points", color=MUTED,
               fontsize=12, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    dots.append(a.scatter([], [], s=18, color=col, alpha=0.5, lw=0))
    cur.append(a.scatter([], [], s=60, color=col, edgecolor="white", lw=1.2, zorder=5))
    xs = np.arange(M)
    bars.append(ab.bar(xs, np.zeros(M), width=0.62, color=col, zorder=2))
    ab.bar(xs, w_true[order], width=0.62, fill=False, edgecolor=INK, lw=1.6, zorder=3)
    ab.set_ylim(0, 1.0); ab.set_xticks(xs)
    ab.set_xticklabels([f"mode {k + 1}" for k in range(M)])
    if j == 0:
        ab.set_ylabel("weight")
    ab.spines[["top", "right"]].set_visible(False)
    ab.grid(axis="y", color="#e6e5e0", lw=0.8, zorder=0)
ax_b[0].text(M - 0.6, 0.93, "outline = true weight", ha="right", va="top", color=MUTED, fontsize=12)

ax_e.set_yscale("log"); ax_e.set_ylim(1e-2, 1.0)
ax_e.set_xlabel("sweeps"); ax_e.set_title("Error of the estimated weights", loc="left", color=INK)
ax_e.set_ylabel("total variation to the truth (log scale)")
ax_e.spines[["top", "right"]].set_visible(False)
ax_e.grid(color="#e6e5e0", lw=0.8)
LINES = [("n", C_NRPT, "NRPT", "bold"), ("r", C_RPT, "reversible PT", "normal"),
         ("w", C_RWM, "no tempering", "normal")]
lns = {k: ax_e.plot([], [], color=c, lw=2.5)[0] for k, c, _, _ in LINES}
labs = {k: ax_e.text(0, 0, "", color=c, fontsize=13, fontweight=fw, va="center") for k, c, _, fw in LINES}
# no title or subtitle: the README caption carries the explanation


def draw(f):
    u = (f + 1) * SPF - 1
    for j, (d, w) in enumerate(((cold_n, w_n), (cold_r, w_r))):
        k0 = max(0, u + 1 - KEEP // d.shape[1])
        dots[j].set_offsets(d[k0:u + 1].reshape(-1, 2))
        cur[j].set_offsets(d[u])
        for b, h in zip(bars[j], w[u][order]):
            b.set_height(h)
    sw = np.arange(1, u + 2)
    for k, _, name, _ in LINES:
        y = np.maximum(tv[k][:u + 1], 1e-2)
        lns[k].set_data(sw, y)
        lift = 1.3 if k == "w" else 1.0  # RWM and RPT start together: keep the labels apart
        labs[k].set_position((u + 8, y[-1] * lift)); labs[k].set_text(f"{name} {tv[k][u]:.2f}")
    ax_s[0].set_xlabel(f"sweep {u + 1}", color=MUTED)
    return []


ax_e.set_xlim(0, n_sw * 1.55)  # room for the end labels
ax_e.set_xticks(np.arange(0, n_sw + 1, 400))
anim = FuncAnimation(fig, draw, frames=N_FRAMES, blit=False)
draw(N_FRAMES - 1)
fig.savefig(os.path.join(HERE, "nrpt_gmm2d_still.png"), dpi=150)
anim.save(os.path.join(HERE, "nrpt_gmm2d.gif"), writer=PillowWriter(fps=FPS), dpi=80)
try:
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    anim.save(os.path.join(HERE, "nrpt_gmm2d.mp4"), dpi=120,
              writer=FFMpegWriter(fps=FPS, codec="libx264",
                                  extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow"]))
except ImportError:
    print("imageio-ffmpeg not installed: skipping the MP4")
