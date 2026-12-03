"""XRR posterior runs (docs/XRR_BENCHMARK_DESIGN.md). One method, one K, one curve
set per call; all curves of the set are sampled in one grouped run.

    PYTHONPATH=src ../layercount/.venv/bin/python benchmarks/xrr_run.py run \
        --K 4 --set cal --method nrpt --n-curves 300 --out results/xrr

Budget per curve and sweep: 128 likelihood evaluations for every method
(NRPT/RPT: 4 ladders x 32 temperatures; RWM: 128 chains; ensemble (stretch move) and de
(differential-evolution MCMC): 128 walkers).
Warmup 4096 sweeps (adaptive for NRPT/RPT/RWM; burn-in for the ensemble), then
8192 production sweeps keeping every 8th -> 1024 per chain. Saved per curve:
4 whole chains x 1024 draws (NRPT/RPT: the 4 ladders' cold slots; RWM: chains 0-3;
ensemble: walkers 0-3, which interact with the other walkers), so indicator ESS can
be computed for the calibration null; the true z; and the best state visited during
production (min chi2 over every evaluated cold/posterior state, and for NRPT/RPT also
over all temperatures), which retention cannot discard.
Nonfinite counts (NaN/+inf densities) are recorded for initialization, warmup and
production separately.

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

from nrptorch import HMC, MALA, NRPT, AdaptationConfig, RandomWalkMH  # noqa: E402
from nrptorch import diagnostics as dg  # noqa: E402
from nrptorch.explorers import rwm_kernel  # noqa: E402

LADDERS, TEMPS, WALKERS = 4, 32, 128


def make_explorer(name: str, NS: int, n_leapfrog: int = 4):
    """Local kernel with its default initial step (adapted during warmup)."""
    if name == "rwm":
        return RandomWalkMH(2.38 / math.sqrt(NS))
    if name == "mala":
        return MALA(MALA.default_step(NS))
    if name == "hmc":
        h = HMC(1.0, n_leapfrog=n_leapfrog)
        h.step_size = h.default_step(NS)
        return h
    raise ValueError(name)
KEEP = 4096  # NPE samples per curve (MCMC methods keep 4 whole chains x n/thin draws)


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
class Best:
    """Per-curve best visited state (max log-likelihood = min chi2), no host sync.
    Rows passed to update() must be group-major with an equal count per group."""

    def __init__(self, G, NS, dev):
        self.ll = torch.full((G,), float("-inf"), dtype=torch.float64, device=dev)
        self.z = torch.zeros(G, NS, dtype=torch.float64, device=dev)

    def update(self, ll, z):
        """ll (G, m), z (G, m, NS)."""
        ll = ll.double()
        ll = torch.where(torch.isfinite(ll), ll, torch.full_like(ll, float("-inf")))  # NaN/+-inf -> no winner
        m, a = ll.max(1)
        zb = torch.gather(z, 1, a[:, None, None].expand(-1, 1, z.shape[2]))[:, 0].double()
        better = m > self.ll
        self.ll = torch.where(better, m, self.ll)
        self.z = torch.where(better[:, None], zb, self.z)

    def chi2(self, pr):
        """chi2 recomputed in float64 at the stored z (not from the float32-kernel ll)."""
        g = torch.arange(self.z.shape[0], device=self.z.device)
        with torch.no_grad():
            z = self.z.to(pr.q.device)
            c2 = pr.chi2(z, g.to(pr.q.device), kernel_dtype=torch.float64)
            ok = torch.isfinite(self.ll.to(pr.q.device)) & torch.isfinite(pr.log_reference(z))
            c2 = torch.where(ok, c2, torch.full_like(c2, float("inf")))  # no valid state visited
        return c2.cpu().numpy(), self.z.cpu().numpy()


def run_pt(pr, exchange, warmup, n, thin, seed, explorer="rwm", n_leapfrog=4):
    from nrptorch.sampler import _diff_diagnostics
    G, NS = pr.G, pr.NS
    s = NRPT(pr.path(), make_explorer(explorer, NS, n_leapfrog), n_temperatures=TEMPS,
             n_ladders=LADDERS * G, n_groups=G, exchange=exchange, device=DEV,
             dtype=torch.float32, seed=seed)
    sync(); t0 = time.perf_counter()
    st, winfo = s.warmup(s.initialize(), warmup, adaptation=AdaptationConfig())
    sync(); t1 = time.perf_counter()
    before = st.diagnostics
    out = torch.empty(n // thin, LADDERS * G, NS, device=DEV, dtype=torch.float32)
    best_cold, best_any = Best(G, NS, DEV), Best(G, NS, DEV)
    with torch.no_grad():
        for i in range(n):
            st = s.sweep(st)
            best_cold.update(st.score[:, -1].view(G, LADDERS), st.x[:, -1].view(G, LADDERS, NS))
            best_any.update(st.score.reshape(G, LADDERS * TEMPS), st.x.reshape(G, LADDERS * TEMPS, NS))
            if (i + 1) % thin == 0:
                out[(i + 1) // thin - 1].copy_(st.x[:, -1])
    sync(); t2 = time.perf_counter()
    d = _diff_diagnostics(st.diagnostics, before).summary(s.exchange)
    w = winfo["cumulative"]
    x = out.view(-1, G, LADDERS, NS).permute(1, 2, 0, 3)  # (G, 4 ladders, S, NS)
    extra = dict(round_trip_rate=d["group_round_trip_rate"].tolist(),
                 barrier=d["group_barrier_estimate"].tolist(),
                 nonfinite_init=None,  # not counted: initialize() redraws nonfinite reference slots or raises
                 nonfinite_warmup=w["nonfinite_local"] + w["nonfinite_exchange"] + w["nonfinite_reference"],
                 nonfinite_sample=d["nonfinite_local"] + d["nonfinite_exchange"] + d["nonfinite_reference"],
                 betas=st.betas.cpu().numpy())
    return x, t1 - t0, t2 - t1, extra, best_cold, best_any


def run_rwm(pr, warmup, n, thin, seed, cfg=AdaptationConfig(), explorer="rwm", n_leapfrog=4):
    """Untempered chains of one local kernel (RWM, MALA or HMC) on the posterior (prior x
    likelihood), WALKERS chains per curve, step size (Robbins-Monro towards the kernel's
    target acceptance) and diagonal preconditioner adapted per curve with the NRPT round
    scheme (no schedule). Chains 0-3 of each curve are retained."""
    G, NS, W = pr.G, pr.NS, WALKERS
    ex = make_explorer(explorer, NS, n_leapfrog)
    target = cfg.target_accept if cfg.target_accept is not None else ex.target_accept
    dev, dt = DEV, torch.float32
    gen = torch.Generator(device=dev).manual_seed(seed)
    grp = torch.arange(G, device=dev).repeat_interleave(W)
    path = pr.path()
    sync(); t0 = time.perf_counter()
    x = pr.sample_reference(G * W, generator=gen, device=dev, dtype=dt)
    lq, sc = path.components(x, grp)
    nf_init = int((torch.isnan(sc) | (sc == float("inf"))).sum())
    beta = torch.ones(G * W, device=dev, dtype=dt)
    log_step = torch.full((G,), math.log(ex.default_step(NS)), device=dev, dtype=dt)
    pre = torch.ones(G, NS, device=dev, dtype=dt)

    def step(x, lq, sc):
        return ex.kernel(path, x, lq, sc, beta, log_step.exp().repeat_interleave(W),
                         pre.repeat_interleave(W, 0), ex.draw(G * W, NS, gen, dev, dt), grp)

    bad_w = torch.zeros((), device=dev, dtype=torch.int64)
    bad_s = torch.zeros((), device=dev, dtype=torch.int64)
    lens = cfg.round_lengths(warmup)
    with torch.no_grad():
        for r, nr in enumerate(lens):
            last = r == len(lens) - 1
            nd = int(cfg.discard_frac * nr)
            s1 = torch.zeros(G, NS, device=dev, dtype=torch.float64)
            s2 = torch.zeros(G, NS, device=dev, dtype=torch.float64)
            cnt = 0
            for i in range(nr):
                x, lq, sc, acc, b = step(x, lq, sc)
                bad_w += b.sum()
                gamma = cfg.rm_scale / (i + 1) ** cfg.rm_kappa
                a = acc.view(G, W).to(dt).mean(1)
                log_step = (log_step + gamma * (a - target)).clamp(math.log(cfg.min_step),
                                                                             math.log(cfg.max_step))
                if i >= nd:
                    xd = x.double().view(G, W, NS)
                    s1 += xd.sum(1); s2 += (xd * xd).sum(1); cnt += W
            if not last and cnt > 1:
                mean = s1 / cnt
                var = (s2 / cnt - mean ** 2).clamp(min=0) * cnt / (cnt - 1)
                w = cnt / (cnt + cfg.precond_prior_n)
                pre = (w * var + (1 - w) * cfg.precond_floor).clamp(min=cfg.precond_floor).to(dt)
                log_step = torch.full_like(log_step, math.log(ex.default_step(NS)))
        sync(); t1 = time.perf_counter()
        out = torch.empty(n // thin, G, LADDERS, NS, device=dev, dtype=dt)
        nacc = torch.zeros((), device=dev, dtype=torch.int64)
        best = Best(G, NS, dev)
        for i in range(n):
            x, lq, sc, acc, b = step(x, lq, sc)
            bad_s += b.sum(); nacc += acc.sum()
            best.update(sc.view(G, W), x.view(G, W, NS))
            if (i + 1) % thin == 0:
                out[(i + 1) // thin - 1].copy_(x.view(G, W, NS)[:, :LADDERS])
        sync(); t2 = time.perf_counter()
    xs = out.permute(1, 2, 0, 3)  # (G, 4 chains, S, NS)
    return xs, t1 - t0, t2 - t1, dict(nonfinite_init=nf_init, nonfinite_warmup=int(bad_w),
                                      nonfinite_sample=int(bad_s), accept=float(nacc) / (n * G * W)), best, None


def run_ensemble(pr, warmup, n, thin, seed, move="stretch"):
    """Batched affine-invariant ensemble (move='stretch', emcee/torchemcee StretchMove) or
    differential-evolution MCMC (move='de', torchemcee DEMove), WALKERS walkers per curve."""
    if move == "stretch":
        step_fn, draw_fn = EN.stretch_step, EN.draw
    elif move == "de":
        step_fn, draw_fn = EN.de_step, EN.draw_de
    elif move == "de_mix":  # ter Braak mixture: base step 1 with probability 0.1 (user, 3 Dec 2026)
        step_fn = EN.de_step
        draw_fn = lambda E, W, g, dev, dt: EN.draw_de(E, W, g, dev, dt, p_jump=0.1)
    else:
        raise ValueError(move)
    G, NS, W = pr.G, pr.NS, WALKERS
    dev, dt = DEV, torch.float32
    gen = torch.Generator(device=dev).manual_seed(seed)
    path = pr.path()
    group = torch.arange(G, device=dev)

    def lp(xf, g):
        lq, sc = path.components(xf, g)
        return torch.where(torch.isfinite(lq), lq + sc, torch.full_like(lq, float("-inf")))
    sync(); t0 = time.perf_counter()
    with torch.no_grad():
        coords = pr.sample_reference(G * W, generator=gen, device=dev, dtype=dt).view(G, W, NS)
        logp = lp(coords.reshape(-1, NS), group.repeat_interleave(W)).view(G, W)
        nf_init = int((torch.isnan(logp) | (logp == float("inf"))).sum())
        bad_w = torch.zeros((), device=dev, dtype=torch.int64)
        for _ in range(warmup):
            coords, logp, _, b = step_fn(coords, logp, lp, draw_fn(G, W, gen, dev, dt), group=group)
            bad_w += b
        sync(); t1 = time.perf_counter()
        out = torch.empty(n // thin, G, LADDERS, NS, device=dev, dtype=dt)
        nacc = torch.zeros((), device=dev, dtype=torch.int64)
        bad_s = torch.zeros((), device=dev, dtype=torch.int64)
        best = Best(G, NS, dev)
        for i in range(n):
            coords, logp, acc, b = step_fn(coords, logp, lp, draw_fn(G, W, gen, dev, dt), group=group)
            nacc += acc.sum(); bad_s += b
            # log-likelihood of the current walkers = log posterior - log prior (no extra
            # likelihood evaluation)
            ll = logp - pr.log_reference(coords.reshape(-1, NS)).view(G, W)
            best.update(ll, coords)
            if (i + 1) % thin == 0:
                out[(i + 1) // thin - 1].copy_(coords[:, :LADDERS])
        sync(); t2 = time.perf_counter()
    return out.permute(1, 2, 0, 3), t1 - t0, t2 - t1, dict(
        nonfinite_init=nf_init, nonfinite_warmup=int(bad_w), nonfinite_sample=int(bad_s),
        accept=float(nacc) / (n * G * W)), best, None


def run_npe(pr, data, seed, run_dir="runs/npe_k4_11ea3df"):
    """KEEP samples per curve from layercount's trained K = 4 NPE (flow over z = logit(u)
    of the 13 structural coordinates). Samples are kept as drawn, including any that
    violate the contrast constraint (they are part of the NPE's distribution; the
    fraction is reported). Not an MCMC: no warmup, chains = 1."""
    import npe as NP  # layercount
    if pr.K != 4:
        raise ValueError("the NPE exists for K = 4 only")
    run = X.LAYERCOUNT / run_dir
    sync(); t0 = time.perf_counter()  # includes checkpoint loading
    meta = json.loads((run / "meta.json").read_text())
    net = NP.NPE(meta["latent"], meta["layers"]).to(DEV)
    net.load_state_dict(torch.load(run / "last.pt", map_location=DEV)["model"])
    net.eval()
    torch.manual_seed(seed)
    G = pr.G
    out = torch.empty(G, KEEP, pr.NS)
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
    flat = out.reshape(-1, pr.NS).to(DEV)
    valid = torch.isfinite(pr.log_reference(flat))
    invalid = float((~valid).double().mean())
    # best over the NPE's own samples (its whole "search"), chi2 in the float32 kernel,
    # contrast-violating samples excluded; Best.chi2 recomputes the winner in float64
    grp = torch.arange(G, device=DEV).repeat_interleave(KEEP)
    with torch.no_grad():
        c2 = torch.cat([pr.chi2(flat[i:i + 65536], grp[i:i + 65536]) for i in range(0, len(flat), 65536)])
    ll = torch.where(valid, -0.5 * c2, torch.full_like(c2, float("-inf")))
    best = Best(G, pr.NS, DEV)
    best.update(ll.view(G, KEEP), flat.view(G, KEEP, pr.NS))
    return out[:, None], 0.0, t1 - t0, dict(frac_contrast_invalid=invalid, npe_run=run_dir,
                                            npe_samples_per_curve=KEEP,
                                            nonfinite_sample=int((~torch.isfinite(flat)).any(1).sum())), best, None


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


def to_cube(pr, z):
    """Sampler coordinates (..., NS) -> layercount cube coordinates logit(u), float64."""
    shp = z.shape
    flat = torch.as_tensor(z).reshape(-1, shp[-1]).to(pr.q.device)
    u = torch.cat([pr.z_to_u(c) for c in flat.split(65536)])
    return torch.logit(u.clamp(1e-12, 1 - 1e-12)).reshape(shp).cpu()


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
    pr = X.XRRProblem(a.K, data["q"], data["y"], data["s"], device=DEV, dtype=torch.float32,
                      sld_param=a.sld_param)
    if DEV.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(DEV)
    if a.explorer != "rwm" and a.method not in ("nrpt", "rpt", "rwm"):
        raise ValueError("--explorer applies to nrpt, rpt and rwm only")
    if a.method in ("nrpt", "rpt"):
        x, tw, ts, extra, b_cold, b_any = run_pt(pr, "deo" if a.method == "nrpt" else "reversible",
                                                 a.warmup, a.n, a.thin, a.seed, a.explorer, a.n_leapfrog)
    elif a.method == "rwm":
        x, tw, ts, extra, b_cold, b_any = run_rwm(pr, a.warmup, a.n, a.thin, a.seed,
                                                  explorer=a.explorer, n_leapfrog=a.n_leapfrog)
    elif a.method == "ensemble":
        x, tw, ts, extra, b_cold, b_any = run_ensemble(pr, a.warmup, a.n, a.thin, a.seed, move="stretch")
    elif a.method in ("de", "de_mix"):
        x, tw, ts, extra, b_cold, b_any = run_ensemble(pr, a.warmup, a.n, a.thin, a.seed, move=a.method)
    elif a.method == "npe":
        x, tw, ts, extra, b_cold, b_any = run_npe(pr, data, a.seed)
    else:
        raise ValueError(a.method)
    c2_cold, z_cold = b_cold.chi2(pr)
    c2_any, z_any = b_any.chi2(pr) if b_any is not None else (c2_cold, z_cold)
    # store everything in layercount cube coordinates z = logit(u), whatever the sampler's
    # parametrization, so analysis and z_true (cube) agree
    x = to_cube(pr, x)
    z_cold = to_cube(pr, torch.as_tensor(z_cold)).numpy()
    z_any = to_cube(pr, torch.as_tensor(z_any)).numpy()
    ess, rh = per_curve_diagnostics(x) if x.shape[1] > 1 else (np.full(pr.G, np.nan),) * 2
    draws = x.cpu().numpy().astype(np.float32)  # (G, chains, S, NS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    variant = "" if (a.explorer == "rwm" and a.sld_param == "cube") else f"_{a.explorer}_{a.sld_param}"
    tag = f"K{a.K}_{a.set}_{a.method}{variant}_n{a.n_curves}_s{a.seed}"
    mcmc = a.method != "npe"
    meta = dict(K=a.K, set=a.set, method=a.method, explorer=a.explorer, sld_param=a.sld_param,
                n_leapfrog=a.n_leapfrog if a.explorer == "hmc" else None,
                n_curves=a.n_curves, seed=a.seed,
                warmup=a.warmup if mcmc else None, n=a.n if mcmc else None, thin=a.thin if mcmc else None,
                t_warmup=tw, t_sample=ts, evals_per_sweep_per_curve=128 if mcmc else None, device=DEV,
                peak_mem_mb=(torch.cuda.max_memory_allocated(DEV) / 2 ** 20 if DEV.startswith("cuda") else None),
                **{k: v for k, v in extra.items() if k != "betas"}, **provenance())
    np.savez_compressed(out / f"{tag}.npz", draws=draws, z_true=data["z_true"], y=data["y"], s=data["s"],
                        q=data["q"], ess_bulk=ess, rhat=rh, idx=data.get("idx", np.arange(a.n_curves)),
                        betas=extra.get("betas", np.zeros(0)),
                        best_chi2_cold=c2_cold, best_z_cold=z_cold, best_chi2_any=c2_any, best_z_any=z_any)
    (out / f"{tag}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(tag, f"warmup {tw:.0f}s sample {ts:.0f}s", f"median ess {np.nanmedian(ess):.0f}",
          f"median rhat {np.nanmedian(rh):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--set", default="cal", choices=["cal", "sel"])
    ap.add_argument("--method", required=True, choices=["nrpt", "rpt", "rwm", "ensemble", "de", "de_mix", "npe"])
    ap.add_argument("--n-curves", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=4096)
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--thin", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/xrr")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--explorer", default="rwm", choices=["rwm", "mala", "hmc"])
    ap.add_argument("--n-leapfrog", type=int, default=4)
    ap.add_argument("--sld-param", default="cube", choices=["cube", "gap"])
    args = ap.parse_args()
    run(args)
