"""XRR posterior runs (docs/XRR_BENCHMARK_DESIGN.md). One method, one K, one curve
set per call; all curves of the set are sampled in one grouped run.

    PYTHONPATH=src ../layercount/.venv/bin/python benchmarks/xrr_run.py run \
        --K 4 --set cal --method nrpt --n-curves 300 --out results/xrr

Budget per curve and sweep: 128 likelihood evaluations for every method
(NRPT/RPT: 4 ladders x 32 temperatures; RWM: 128 chains; ensemble: 128 walkers).
Warmup 4096 sweeps (adaptive for NRPT/RPT/RWM; burn-in for the ensemble), then
8192 production sweeps keeping every 8th -> 1024 per chain. Saved per curve:
4096 draws (NRPT/RPT: all 4 x 1024; RWM/ensemble: a fixed random subset of the
128 x 1024), the true z, and diagnostics.

Curve sets: cal = i.i.d. prior curves (K = 4: first n of layercount's test.npz;
K = 1, 2: simulated with seed 2026 + K); sel = the 300 selected K = 4 curves of
npe_test/ident/selection.json (missed-solution check only, never calibration).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import ensemble as EN  # noqa: E402
import xrr as X  # noqa: E402

from nrptorch import NRPT, AdaptationConfig, RandomWalkMH  # noqa: E402
from nrptorch import diagnostics as dg  # noqa: E402
from nrptorch.explorers import rwm_kernel  # noqa: E402

LADDERS, TEMPS, WALKERS = 4, 32, 128
KEEP = 4096


DEV = "cuda"


def sync():
    if DEV.startswith("cuda"):
        torch.cuda.synchronize(DEV)


def curve_set(K, name, n):
    if name == "cal":
        return X.load_npe_testset(n) if K == 4 else X.simulate_curves(K, n, seed=2026 + K)
    if name == "sel":
        if K != 4:
            raise ValueError("sel exists for K = 4 only")
        idx = np.array(json.loads((X.LAYERCOUNT / "runs/npe_test/ident/selection.json").read_text())["idx"])[:n]
        te = np.load(X.LAYERCOUNT / "runs/npe_test/eval/test.npz")
        u = te["units"][idx, :X.n_struct(4)]
        z = np.log(np.clip(u, 1e-12, 1)) - np.log1p(-np.clip(u, 0, 1 - 1e-12))
        return dict(q=te["q"][idx[0]], y=te["y"][idx].astype(np.float64), s=te["s"][idx].astype(np.float64),
                    z_true=z, idx=idx)
    raise ValueError(name)


# ------------------------------------------------------------------ methods
def run_pt(pr, exchange, warmup, n, thin, seed):
    G, NS = pr.G, pr.NS
    s = NRPT(pr.path(), RandomWalkMH(2.38 / math.sqrt(NS)), n_temperatures=TEMPS,
             n_ladders=LADDERS * G, n_groups=G, exchange=exchange, device=DEV,
             dtype=torch.float32, seed=seed)
    sync(); t0 = time.perf_counter()
    st, winfo = s.warmup(s.initialize(), warmup, adaptation=AdaptationConfig())
    sync(); t1 = time.perf_counter()
    res = s.sample(st, n, thin=thin)
    sync(); t2 = time.perf_counter()
    x = res.samples.view(-1, G, LADDERS, NS).permute(1, 2, 0, 3)  # (G, chains, S, NS)
    d = res.diagnostics
    extra = dict(round_trip_rate=d["group_round_trip_rate"].tolist(),
                 barrier=d["group_barrier_estimate"].tolist(),
                 nonfinite=d["nonfinite_local"] + d["nonfinite_exchange"] + d["nonfinite_reference"],
                 betas=res.state.betas.cpu().numpy())
    return x, t1 - t0, t2 - t1, extra


def run_rwm(pr, warmup, n, thin, seed, cfg=AdaptationConfig()):
    """Untempered RWM on the posterior (prior x likelihood), WALKERS chains per curve,
    step size (Robbins-Monro) and diagonal preconditioner adapted per curve with the
    NRPT round scheme (no schedule)."""
    G, NS, W = pr.G, pr.NS, WALKERS
    dev, dt = DEV, torch.float32
    gen = torch.Generator(device=dev).manual_seed(seed)
    grp = torch.arange(G, device=dev).repeat_interleave(W)
    path = pr.path()
    sync(); t0 = time.perf_counter()
    x = pr.sample_reference(G * W, generator=gen, device=dev, dtype=dt)
    lq, sc = path.components(x, grp)
    beta = torch.ones(G * W, device=dev, dtype=dt)
    log_step = torch.full((G,), math.log(2.38 / math.sqrt(NS)), device=dev, dtype=dt)
    pre = torch.ones(G, NS, device=dev, dtype=dt)

    def step(x, lq, sc):
        z = torch.randn(G * W, NS, generator=gen, device=dev, dtype=dt)
        lu = torch.log(torch.rand(G * W, generator=gen, device=dev, dtype=dt))
        return rwm_kernel(path, x, lq, sc, beta, log_step.exp().repeat_interleave(W),
                          pre.repeat_interleave(W, 0), z, lu, grp)

    bad = torch.zeros((), device=dev, dtype=torch.int64)
    lens = cfg.round_lengths(warmup)
    for r, nr in enumerate(lens):
        last = r == len(lens) - 1
        nd = int(cfg.discard_frac * nr)
        s1 = torch.zeros(G, NS, device=dev, dtype=torch.float64)
        s2 = torch.zeros(G, NS, device=dev, dtype=torch.float64)
        cnt = 0
        for i in range(nr):
            x, lq, sc, acc, b = step(x, lq, sc)
            bad += b.sum()
            gamma = cfg.rm_scale / (i + 1) ** cfg.rm_kappa
            a = acc.view(G, W).to(dt).mean(1)
            log_step = (log_step + gamma * (a - cfg.target_accept)).clamp(math.log(cfg.min_step),
                                                                         math.log(cfg.max_step))
            if i >= nd:
                xd = x.double().view(G, W, NS)
                s1 += xd.sum(1); s2 += (xd * xd).sum(1); cnt += W
        if not last and cnt > 1:
            mean = s1 / cnt
            var = (s2 / cnt - mean ** 2).clamp(min=0) * cnt / (cnt - 1)
            w = cnt / (cnt + cfg.precond_prior_n)
            pre = (w * var + (1 - w) * cfg.precond_floor).clamp(min=cfg.precond_floor).to(dt)
            log_step = torch.full_like(log_step, math.log(2.38 / math.sqrt(NS)))
    sync(); t1 = time.perf_counter()
    out = torch.empty(n // thin, G * W, NS, device=dev, dtype=dt)
    nacc = torch.zeros((), device=dev, dtype=torch.int64)
    for i in range(n):
        x, lq, sc, acc, b = step(x, lq, sc)
        bad += b.sum(); nacc += acc.sum()
        if (i + 1) % thin == 0:
            out[(i + 1) // thin - 1].copy_(x)
    sync(); t2 = time.perf_counter()
    xs = out.view(-1, G, W, NS).permute(1, 2, 0, 3)  # (G, W, S, NS)
    return xs, t1 - t0, t2 - t1, dict(nonfinite=int(bad), accept=float(nacc) / (n * G * W))


def run_ensemble(pr, warmup, n, thin, seed):
    G, NS, W = pr.G, pr.NS, WALKERS
    dev, dt = DEV, torch.float32
    gen = torch.Generator(device=dev).manual_seed(seed)
    path = pr.path()
    group = torch.arange(G, device=dev)

    def lp(xf, g):
        lq, sc = path.components(xf, g)
        return torch.where(torch.isfinite(lq), lq + sc, torch.full_like(lq, float("-inf")))
    sync(); t0 = time.perf_counter()
    coords = pr.sample_reference(G * W, generator=gen, device=dev, dtype=dt).view(G, W, NS)
    logp = lp(coords.reshape(-1, NS), group.repeat_interleave(W)).view(G, W)
    for _ in range(warmup):
        coords, logp, _ = EN.stretch_step(coords, logp, lp, EN.draw(G, W, gen, dev, dt), group=group)
    sync(); t1 = time.perf_counter()
    out = torch.empty(n // thin, G, W, NS, device=dev, dtype=dt)
    nacc = torch.zeros((), device=dev, dtype=torch.int64)
    for i in range(n):
        coords, logp, acc = EN.stretch_step(coords, logp, lp, EN.draw(G, W, gen, dev, dt), group=group)
        nacc += acc.sum()
        if (i + 1) % thin == 0:
            out[(i + 1) // thin - 1].copy_(coords)
    sync(); t2 = time.perf_counter()
    nonfinite = int((~torch.isfinite(logp)).sum())
    return out.permute(1, 2, 0, 3), t1 - t0, t2 - t1, dict(nonfinite_final=nonfinite,
                                                          accept=float(nacc) / (n * G * W))


def run_npe(pr, data, seed, run_dir="runs/npe_k4_11ea3df"):
    """KEEP samples per curve from layercount's trained K = 4 NPE (flow over z = logit(u)
    of the 13 structural coordinates). Samples are kept as drawn, including any that
    violate the contrast constraint (they are part of the NPE's distribution; the
    fraction is reported). Not an MCMC: no warmup, chains = 1."""
    import npe as NP  # layercount
    if pr.K != 4:
        raise ValueError("the NPE exists for K = 4 only")
    run = X.LAYERCOUNT / run_dir
    meta = json.loads((run / "meta.json").read_text())
    net = NP.NPE(meta["latent"], meta["layers"]).to(DEV)
    net.load_state_dict(torch.load(run / "last.pt", map_location=DEV)["model"])
    net.eval()
    torch.manual_seed(seed)
    G = pr.G
    out = torch.empty(G, KEEP, pr.NS)
    sync(); t0 = time.perf_counter()
    with torch.no_grad():
        for g in range(G):
            b = dict(q=torch.as_tensor(data["q"][None], dtype=torch.float32, device=DEV),
                     y=torch.as_tensor(data["y"][g:g + 1], dtype=torch.float32, device=DEV),
                     mask=torch.ones(1, len(data["q"]), dtype=torch.bool, device=DEV),
                     s=torch.as_tensor(data["s"][g:g + 1], dtype=torch.float32, device=DEV),
                     qmin=torch.full((1,), float(data["q"][0]), device=DEV),
                     qmax=torch.full((1,), float(data["q"][-1]), device=DEV),
                     N=torch.full((1,), len(data["q"]), device=DEV))
            z = net.flow.sample(KEEP, context=net.context(b)).reshape(KEEP, pr.NS)
            out[g] = z.float().cpu()
    sync(); t1 = time.perf_counter()
    invalid = float((~torch.isfinite(pr.log_reference(out.reshape(-1, pr.NS).to(DEV)))).double().mean())
    return out[:, None], 0.0, t1 - t0, dict(frac_contrast_invalid=invalid, npe_run=run_dir)


def per_curve_diagnostics(x):
    """x (G, chains, S, NS) -> per curve min bulk ESS and max R-hat over coordinates.
    Chains are independent for NRPT/RPT/RWM; ensemble walkers interact, so their
    'chains' are not independent and R-hat/ESS are reported but not comparable."""
    G, C, S, NS = x.shape
    xn = x.double().cpu().numpy()
    ess, rh = np.full(G, np.nan), np.full(G, np.nan)
    for g in range(G):
        e, r = [], []
        for j in range(NS):
            xj = xn[g, :, :, j].T  # (S, C)
            try:
                e.append(dg.ess_bulk(xj)); r.append(dg.rhat(xj))
            except ValueError:
                e.append(np.nan); r.append(np.nan)
        ess[g], rh[g] = np.min(e), np.max(r)
    return ess, rh


def subsample(x, keep, seed):
    """(G, chains, S, NS) -> (G, keep, NS): all draws if chains*S == keep, else a fixed
    random subset (same indices for every curve)."""
    G, C, S, NS = x.shape
    flat = x.reshape(G, C * S, NS)
    if C * S == keep:
        return flat
    idx = torch.randperm(C * S, generator=torch.Generator().manual_seed(seed))[:keep]
    return flat[:, idx.to(flat.device)]


def provenance():
    root = Path(__file__).resolve().parent.parent
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "benchmarks"],
                                         cwd=root, text=True).strip())
    return dict(commit=commit, dirty=dirty, torch=torch.__version__,
                hardware=torch.cuda.get_device_name(DEV) if DEV.startswith("cuda") else "cpu")


def run(a):
    data = curve_set(a.K, a.set, a.n_curves)
    global DEV
    DEV = a.device
    pr = X.XRRProblem(a.K, data["q"], data["y"], data["s"], device=DEV, dtype=torch.float32)
    if DEV.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(DEV)
    if a.method in ("nrpt", "rpt"):
        x, tw, ts, extra = run_pt(pr, "deo" if a.method == "nrpt" else "reversible",
                                  a.warmup, a.n, a.thin, a.seed)
    elif a.method == "rwm":
        x, tw, ts, extra = run_rwm(pr, a.warmup, a.n, a.thin, a.seed)
    elif a.method == "ensemble":
        x, tw, ts, extra = run_ensemble(pr, a.warmup, a.n, a.thin, a.seed)
    elif a.method == "npe":
        x, tw, ts, extra = run_npe(pr, data, a.seed)
    else:
        raise ValueError(a.method)
    ess, rh = per_curve_diagnostics(x) if x.shape[1] > 1 else (np.full(pr.G, np.nan),) * 2
    draws = subsample(x, KEEP, a.seed).cpu().numpy().astype(np.float32)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"K{a.K}_{a.set}_{a.method}_n{a.n_curves}_s{a.seed}"
    meta = dict(K=a.K, set=a.set, method=a.method, n_curves=a.n_curves, seed=a.seed, warmup=a.warmup,
                n=a.n, thin=a.thin, t_warmup=tw, t_sample=ts,
                evals_per_sweep_per_curve=128, device=DEV,
                peak_mem_mb=(torch.cuda.max_memory_allocated(DEV) / 2 ** 20 if DEV.startswith("cuda") else None),
                **{k: v for k, v in extra.items() if k != "betas"}, **provenance())
    np.savez_compressed(out / f"{tag}.npz", draws=draws, z_true=data["z_true"], y=data["y"], s=data["s"],
                        q=data["q"], ess_bulk=ess, rhat=rh, idx=data.get("idx", np.arange(a.n_curves)),
                        betas=extra.get("betas", np.zeros(0)))
    (out / f"{tag}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(tag, f"warmup {tw:.0f}s sample {ts:.0f}s", f"median ess {np.nanmedian(ess):.0f}",
          f"median rhat {np.nanmedian(rh):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--set", default="cal", choices=["cal", "sel"])
    ap.add_argument("--method", required=True, choices=["nrpt", "rpt", "rwm", "ensemble", "npe"])
    ap.add_argument("--n-curves", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=4096)
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--thin", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/xrr")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run(args)
