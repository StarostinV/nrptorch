"""Benchmark runner (spec section 11).

Methods (same random-walk kernel and the same warmup adaptation everywhere):
  nrpt  NRPT, deterministic even-odd exchange, adaptive schedule + local tuning
  rpt   same with randomized parity (reversible baseline)
  rwm   untempered batched RWM at beta = 1, C = B*K chains (equal target
        evaluations per sweep: NRPT spends B*(1 + L*(K-1)) = B*K at L = 1),
        step size + diagonal preconditioner adapted with the same round scheme

Budget: identical warmup and production sweep counts, hence identical target
evaluation counts across methods at L = 1 (evals_total includes the B*K
initialization evaluations). Wall time is CUDA-synchronized on the selected
device: t_warmup = initialization + adaptive warmup; t_sample = production
sweeps incl. output storage and the diagnostic summary. Ground truth, metric
computation and setup are excluded, so t_warmup + t_sample is sampler time,
not campaign time.

Initialization: "reference" (overdispersed draws from the reference, every
slot / chain) or "missed" (every slot / chain starts at exact draws from the
majority mode only; multimodal targets) per spec 11.

Caveats: chains share warmup-adapted parameters (pooled adaptation), so
between-chain standard errors condition on the tuning; seeds replicate it.
w_se measures between-chain spread only: chains all trapped in one wrong mode
give w_se = 0, so read it with w_err, ind_ess and rhat. frac_switch counts
chains with at least one draw in each mode region, not transition rates.

Metrics on production cold draws (S, C, D), chains = independent ladders
(or independent RWM chains):
  ess_bulk_min / ess_tail_min / ess_mean_min : min over the first <=16 coords
  rhat_max                                    : rank-normalized split R-hat
  mean_err  = max_d |mean_hat_d - mu_d| / sd_d (truth from 1e6 exact draws)
  sd_err    = max_d |sd_hat_d / sd_d - 1|
  w_hat, w_se: indicator weight and its between-chain standard error
  frac_switch: fraction of chains whose cold draws visit both modes
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import targets as T  # noqa: E402

from nrptorch import (NRPT, AdaptationConfig, DiagNormalReference, GeometricPath,  # noqa: E402
                      RandomWalkMH)
from nrptorch import diagnostics as dg  # noqa: E402
from nrptorch.explorers import rwm_kernel  # noqa: E402

MAX_COORDS = 16


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


def make_path(t: T.Target):
    ref = DiagNormalReference(torch.zeros(t.D, dtype=torch.float64), t.ref_scale)
    return GeometricPath(ref.log_prob, ref.sample, log_target=t.log_prob)


def provenance(device):
    try:
        root = Path(__file__).resolve().parent.parent
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "benchmarks"],
                                             cwd=root, text=True).strip())
    except Exception:
        commit, dirty = "unknown", True
    dev = torch.device(device)
    return dict(commit=commit, dirty=dirty, torch=torch.__version__,
                cuda=torch.version.cuda,
                hardware=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu")


# ------------------------------------------------------------------ methods
def missed_mode_init(t, n, seed, device, dtype):
    """n exact draws from one mode only: the largest GMM component, or the
    majority indicator region (indicator False) for two-mode targets."""
    g = torch.Generator().manual_seed(10_000 + seed)
    if t.start_sample is not None:
        return t.start_sample(n, g).to(device=device, dtype=dtype)
    out = []
    while sum(o.shape[0] for o in out) < n:
        x = t.exact_sample(4 * n, g)
        out.append(x[~t.indicator(x)])
    return torch.cat(out)[:n].to(device=device, dtype=dtype)


def make_explorer(name: str, D: int, n_leapfrog: int = 8):
    """Local kernel by name, with its default initial step (adaptation tunes it)."""
    from nrptorch import HMC, MALA
    if name == "rwm":
        return RandomWalkMH(2.38 / math.sqrt(D))
    if name == "mala":
        return MALA(MALA.default_step(D))
    if name == "hmc":
        h = HMC(1.0, n_leapfrog=n_leapfrog)
        h.step_size = h.default_step(D)
        return h
    raise ValueError(name)


def grad_cost(explorer) -> tuple[float, float]:
    """(density evaluations, gradient evaluations) per explored row and local step.
    RWM: 1 density; MALA: 2 densities with gradients (current state, proposal);
    HMC with jitter: on average (L + ceil(L/2))/2 + 1 densities with gradients."""
    if explorer.name == "rwm":
        return 1.0, 0.0
    if explorer.name == "mala":
        return 2.0, 2.0
    lo = (explorer.n_leapfrog + 1) // 2 if explorer.jitter else explorer.n_leapfrog
    m = (lo + explorer.n_leapfrog) / 2 + 1
    return m, m


def run_pt(t, K, B, exchange, warmup, n, seed, device, dtype, L=1, init="reference", thin=1,
           explorer="rwm"):
    path = make_path(t)
    ex = make_explorer(explorer, t.D)
    s = NRPT(path, ex, n_temperatures=K, n_ladders=B,
             n_local_steps=L, exchange=exchange, device=device, dtype=dtype, seed=seed)
    x0 = missed_mode_init(t, B * K, seed, device, dtype).view(B, K, t.D) if init == "missed" else None
    sync(device)
    t0 = time.perf_counter()
    st = s.initialize(x0)
    st, winfo = s.warmup(st, warmup, adaptation=AdaptationConfig())
    sync(device)
    t1 = time.perf_counter()
    res = s.sample(st, n, thin=thin)
    sync(device)
    t2 = time.perf_counter()
    d = res.diagnostics
    extra = dict(
        round_trip_rate=d["round_trip_rate"], barrier=d["barrier_estimate"],
        predicted_rt=d.get("predicted_round_trip_rate"),
        edge_rej_min=float(np.nanmin(d["edge_rejection"].numpy())),
        edge_rej_max=float(np.nanmax(d["edge_rejection"].numpy())),
        local_acc_min=float(np.nanmin(d["local_accept_rate"].numpy())),
        local_acc_max=float(np.nanmax(d["local_accept_rate"].numpy())),
        nonfinite_sample=d["nonfinite_local"] + d["nonfinite_exchange"] + d["nonfinite_reference"],
        nonfinite_warmup=sum(winfo["cumulative"][k] for k in
                             ("nonfinite_local", "nonfinite_exchange", "nonfinite_reference")),
        betas=[round(float(b), 6) for b in res.state.betas],
        warmup_barrier=[round(r["barrier"], 4) for r in winfo["rounds"]],
    )
    evals_per_sweep = B * (1 + L * (K - 1))
    return res.samples, t1 - t0, t2 - t1, evals_per_sweep, extra


def run_rwm(t, C, warmup, n, seed, device, dtype, cfg=AdaptationConfig(), init="reference", thin=1,
            explorer="rwm"):
    """Untempered batched chains of one local kernel (RWM, MALA or HMC) with the same
    round-based adaptation as NRPT (step size towards the kernel's target acceptance,
    diagonal preconditioner; no schedule). RWM draws and numerics are unchanged."""
    path = make_path(t)
    D = t.D
    ex = make_explorer(explorer, D)
    target = cfg.target_accept if cfg.target_accept is not None else ex.target_accept
    gen = torch.Generator(device=device).manual_seed(seed)
    x0 = missed_mode_init(t, C, seed, device, dtype) if init == "missed" else None
    sync(device)
    t0 = time.perf_counter()
    bad_w = torch.zeros((), device=device, dtype=torch.int64)
    bad_s = torch.zeros((), device=device, dtype=torch.int64)
    with torch.no_grad():
        x = x0 if x0 is not None else path.sample_reference(C, generator=gen, device=device, dtype=dtype)
        lq, sc = path.components(x)
        beta = torch.ones(C, device=device, dtype=dtype)
        log_step = torch.tensor(math.log(ex.default_step(D)), device=device, dtype=dtype)
        pre = torch.ones(C, D, device=device, dtype=dtype)

        def step(x, lq, sc, log_step):
            return ex.kernel(path, x, lq, sc, beta, log_step.exp().expand(C), pre,
                             ex.draw(C, D, gen, device, dtype))

        lens = cfg.round_lengths(warmup)
        for r, nr in enumerate(lens):
            last = r == len(lens) - 1
            nd = int(cfg.discard_frac * nr)
            s1 = torch.zeros(D, device=device, dtype=torch.float64)
            s2 = torch.zeros(D, device=device, dtype=torch.float64)
            cnt = 0
            for i in range(nr):
                x, lq, sc, acc, bad = step(x, lq, sc, log_step)
                bad_w += bad.sum()
                if cfg.adapt_step_size:
                    gamma = cfg.rm_scale / (i + 1) ** cfg.rm_kappa
                    log_step = (log_step + gamma * (acc.to(dtype).mean() - target)).clamp(
                        math.log(cfg.min_step), math.log(cfg.max_step))
                if i >= nd:
                    xd = x.double()
                    s1 += xd.sum(0)
                    s2 += (xd * xd).sum(0)
                    cnt += C
            if not last and cnt > 1 and cfg.adapt_precond:
                mean = s1 / cnt
                var = (s2 / cnt - mean ** 2).clamp(min=0) * cnt / (cnt - 1)
                w = cnt / (cnt + cfg.precond_prior_n)
                v = (w * var + (1 - w) * cfg.precond_floor).clamp(min=cfg.precond_floor)
                pre = v.to(dtype).expand(C, D).clone()
                log_step = torch.tensor(math.log(ex.default_step(D)), device=device, dtype=dtype)
        sync(device)
        t1 = time.perf_counter()
        out = torch.empty(n // thin, C, D, dtype=dtype, device=device)
        nacc = torch.zeros((), device=device, dtype=torch.int64)
        for i in range(n):
            x, lq, sc, acc, bad = step(x, lq, sc, log_step)
            nacc += acc.sum()
            bad_s += bad.sum()
            if (i + 1) % thin == 0:
                out[(i + 1) // thin - 1].copy_(x)
        sync(device)
        t2 = time.perf_counter()
    extra = dict(local_acc_min=float(nacc) / (n * C), local_acc_max=float(nacc) / (n * C),
                 nonfinite_warmup=int(bad_w), nonfinite_sample=int(bad_s))
    return out, t1 - t0, t2 - t1, C, extra


def run_ensemble_gmm(t, C, warmup, n, seed, device, dtype, move, W=128, init="reference", thin=1):
    """C/W independent ensembles of W walkers (stretch move or DE-MC, panpe torchemcee
    algorithms, batched); same evaluations per sweep as C RWM chains. No adaptation; the
    warmup is burn-in. Walkers within an ensemble interact, so R-hat/ESS over walkers are
    not comparable to independent chains (recorded with ensemble=True)."""
    import ensemble as EN
    if C % W:
        raise ValueError("C must be a multiple of W")
    E = C // W
    if move == "stretch":
        step_fn, draw_fn = EN.stretch_step, EN.draw
    elif move == "de":
        step_fn, draw_fn = EN.de_step, EN.draw_de
    elif move == "de_mix":  # ter Braak mixture: base step 1 with probability 0.1
        step_fn = EN.de_step
        draw_fn = lambda E_, W_, g, dev, dt: EN.draw_de(E_, W_, g, dev, dt, p_jump=0.1)
    else:
        raise ValueError(move)
    gen = torch.Generator(device=device).manual_seed(seed)
    ref_std = t.ref_scale.to(device=device, dtype=dtype)

    def lp(x, g=None):
        return t.log_prob(x)
    x0 = (missed_mode_init(t, C, seed, device, dtype) if init == "missed"
          else ref_std * torch.randn(C, t.D, generator=gen, device=device, dtype=dtype))
    sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        coords = x0.view(E, W, t.D)
        logp = lp(coords.reshape(-1, t.D)).view(E, W)
        bad_w = torch.zeros((), device=device, dtype=torch.int64)
        for _ in range(warmup):
            coords, logp, _, b = step_fn(coords, logp, lp, draw_fn(E, W, gen, device, dtype))
            bad_w += b
        sync(device)
        t1 = time.perf_counter()
        out = torch.empty(n // thin, C, t.D, dtype=dtype, device=device)
        nacc = torch.zeros((), device=device, dtype=torch.int64)
        bad_s = torch.zeros((), device=device, dtype=torch.int64)
        for i in range(n):
            coords, logp, acc, b = step_fn(coords, logp, lp, draw_fn(E, W, gen, device, dtype))
            nacc += acc.sum(); bad_s += b
            if (i + 1) % thin == 0:
                out[(i + 1) // thin - 1].copy_(coords.reshape(C, t.D))
        sync(device)
        t2 = time.perf_counter()
    acc_rate = float(nacc) / (n * C)
    return out, t1 - t0, t2 - t1, C, dict(local_acc_min=acc_rate, local_acc_max=acc_rate, ensemble=True,
                                          nonfinite_warmup=int(bad_w), nonfinite_sample=int(bad_s))


# ------------------------------------------------------------------ metrics
def metrics(samples: torch.Tensor, t: T.Target) -> dict:
    x = samples.detach().double().cpu()
    S, C, D = x.shape
    dims = list(range(min(D, MAX_COORDS)))
    eb, et, em, rh = [], [], [], []
    for d in dims:
        xd = x[:, :, d].numpy()
        eb.append(dg.ess_bulk(xd))
        et.append(dg.ess_tail(xd))
        em.append(dg.ess_mean(xd))
        rh.append(dg.rhat(xd) if C > 1 else float("nan"))
    mu, sd = t.truth["mean"], t.truth["sd"]
    m_hat = x.mean((0, 1))
    s_hat = x.reshape(-1, D).std(0)
    out = dict(
        S=S, C=C,
        # NaN-propagating: a frozen/constant coordinate makes the minimum NaN
        ess_bulk_min=float(np.min(eb)), ess_tail_min=float(np.min(et)),
        ess_mean_min=float(np.min(em)), rhat_max=float(np.max(rh)) if C > 1 else None,
        # a coordinate is invalid if any of its diagnostics is non-finite (frozen /
        # constant chains give NaN ESS or R-hat = inf); counted once per coordinate
        n_invalid_coords=int(sum(
            not all(np.isfinite(v) for v in ((eb[i], et[i], em[i]) + ((rh[i],) if C > 1 else ())))
            for i in range(len(dims)))),
        mean_err=float(((m_hat - mu).abs() / sd).max()),
        sd_err=float((s_hat / sd - 1).abs().max()),
    )
    if t.responsibilities is not None:  # Gaussian mixture: exact weights via E_p[r_m] = w_m
        w = t.truth["weights"]
        M = w.numel()
        r = torch.cat([t.responsibilities(c) for c in x.reshape(-1, D).split(65536)]).view(S, C, M)
        per_chain = r.mean(0)  # (C, M)
        w_hat = per_chain.mean(0)
        cov_hat = torch.cov(x.reshape(-1, D).T)
        sdt = t.truth["sd"]
        out.update(
            gmm_tv=float(0.5 * (w_hat - w).abs().sum()),
            gmm_w_err_max=float((w_hat - w).abs().max()),
            gmm_missed=int((w_hat < w / 10).sum()),  # components with < 10% of their mass
            gmm_n_comp=M,
            # SE of the pooled statistic: bootstrap over chains (chains are the independent units)
            gmm_tv_se=_boot_tv_se(per_chain, w) if C > 1 else None,
            # chains that visit every component at least once (responsibility > 0.5 in some draw)
            gmm_frac_chains_all=float(((r > 0.5).any(0).all(-1)).double().mean()),
            cov_err=float(((cov_hat - t.truth["cov"]) / torch.outer(sdt, sdt)).abs().max()),
        )
    if t.indicator is not None:
        ind = t.indicator(x).double()  # (S, C)
        per_chain = ind.mean(0)
        out.update(
            w_true=t.truth["w_ind"], w_hat=float(per_chain.mean()),
            w_se=float(per_chain.std() / math.sqrt(C)) if C > 1 else None,
            w_err=abs(float(per_chain.mean()) - t.truth["w_ind"]),
            ind_ess=dg.ess_mean(ind.numpy()),
            frac_switch=float(((per_chain > 0) & (per_chain < 1)).double().mean()),
        )
    return out


def _boot_tv_se(per_chain: torch.Tensor, w: torch.Tensor, n_boot: int = 2000, seed: int = 0) -> float:
    """SD over chain-bootstrap resamples of 0.5 * sum_m |mean_c(per_chain)_m - w_m|."""
    g = torch.Generator().manual_seed(seed)
    C = per_chain.shape[0]
    idx = torch.randint(C, (n_boot, C), generator=g)
    tv = 0.5 * (per_chain[idx].mean(1) - w).abs().sum(-1)
    return float(tv.std())


def run_one(cfg: dict, device, dtype) -> dict:
    t = T.get(cfg["target"])
    torch.manual_seed(0)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    init = cfg.get("init", "reference")
    if init not in ("reference", "missed"):
        raise ValueError(f"unknown init {init!r}")
    if init == "missed" and t.indicator is None and t.start_sample is None:
        raise ValueError("missed-mode init needs a multimodal target")
    explorer = cfg.get("explorer", "rwm")
    if cfg["method"] in ("nrpt", "rpt"):
        samples, tw, ts, eps, extra = run_pt(
            t, cfg["K"], cfg["B"], "deo" if cfg["method"] == "nrpt" else "reversible",
            cfg["warmup"], cfg["n"], cfg["seed"], device, dtype, init=init, thin=cfg.get("thin", 1),
            explorer=explorer)
    elif cfg["method"] in ("ens", "de", "de_mix"):
        samples, tw, ts, eps, extra = run_ensemble_gmm(
            t, cfg["K"] * cfg["B"], cfg["warmup"], cfg["n"], cfg["seed"], device, dtype,
            move="stretch" if cfg["method"] == "ens" else cfg["method"], init=init, thin=cfg.get("thin", 1))
    else:
        samples, tw, ts, eps, extra = run_rwm(t, cfg["K"] * cfg["B"], cfg["warmup"], cfg["n"],
                                              cfg["seed"], device, dtype, init=init,
                                              thin=cfg.get("thin", 1), explorer=explorer)
    m = metrics(samples, t)
    rec = dict(cfg, D=t.D, family=t.family, device=str(device), dtype=str(dtype),
               t_warmup=tw, t_sample=ts, evals_per_sweep=eps,
               evals_total=cfg["K"] * cfg["B"] + eps * (cfg["warmup"] + cfg["n"]),
               peak_mem_mb=(torch.cuda.max_memory_allocated(dev) / 2 ** 20
                            if dev.type == "cuda" else None),
               **m, **extra)
    rec["valid"] = bool(m["n_invalid_coords"] == 0)
    rec["ess_bulk_per_s"] = m["ess_bulk_min"] / ts
    rec["ess_bulk_per_s_total"] = m["ess_bulk_min"] / (tw + ts)
    rec["ess_bulk_per_Meval"] = m["ess_bulk_min"] / (eps * cfg["n"] / 1e6)
    rec["thin"] = cfg.get("thin", 1)
    rec["explorer"] = explorer
    if cfg["method"] in ("nrpt", "rpt", "rwm"):
        dens, grads = grad_cost(make_explorer(explorer, t.D))
        rows = cfg["B"] * (cfg["K"] - 1) if cfg["method"] != "rwm" else cfg["K"] * cfg["B"]
        rec["density_evals_per_sweep"] = (cfg["B"] if cfg["method"] != "rwm" else 0) + rows * dens
        rec["grad_evals_per_sweep"] = rows * grads
    if "ind_ess" in m:
        rec["ind_ess_per_s"] = m["ind_ess"] / ts if m["ind_ess"] == m["ind_ess"] else 0.0
    return rec


# ------------------------------------------------------------------ suites
def main_suite(seeds=(0, 1, 2), K=32, B=16, warmup=4096, n=8192):
    for target in [t for t in T.SUITE if t not in T.GMM_SUITE]:
        inits = ["reference"] + (["missed"] if T.get(target).indicator is not None else [])
        for init in inits:
            for seed in seeds:
                for method in ("nrpt", "rpt", "rwm"):
                    yield dict(suite="main", target=target, method=method, K=K, B=B,
                               warmup=warmup, n=n, seed=seed, init=init)


def allocation_suite(targets=("mix_sep_10", "funnel_10", "gauss_iso_16"),
                     Ks=(8, 16, 32, 64, 128, 256), Bs=(4, 16, 64), warmup=4096, n=8192, seed=0):
    for target in targets:
        for K in Ks:
            for B in Bs:
                yield dict(suite="allocation", target=target, method="nrpt", K=K, B=B,
                           warmup=warmup, n=n, seed=seed, init="reference")


def gmm_suite(seeds=(0, 1, 2), K=128, B=16, warmup=4096, n=8192):
    """K = 128: the prior-like reference is broad, so the barrier grows ~ D log(width ratio);
    sweep cost is flat to ~16k states on the GPU, so the larger ladder is nearly free.
    RWM gets B*K = 2048 chains (equal evaluations per sweep). Every 4th production
    draw is kept (2048 per chain): diagnostics on 8192 x 2048 x 32 full draws take
    ~10 min per run on the CPU. ESS is computed on the retained draws, so it can only
    be lower than on the full chain (by at most 4x, when draws are nearly independent);
    the same thinning applies to every method."""
    for target in T.GMM_SUITE:
        for init in ("reference", "missed"):
            for seed in seeds:
                for method in ("nrpt", "rpt", "rwm"):
                    yield dict(suite="gmm", target=target, method=method, K=K, B=B,
                               warmup=warmup, n=n, seed=seed, init=init, thin=4)


def gmm_ensemble_suite(seeds=(0, 1, 2), K=128, B=16, warmup=4096, n=8192):
    """Population baselines on the GMM targets (added 3 Dec 2026): stretch-move ensemble and
    DE-MC, 16 ensembles x 128 walkers = 2048 evaluations per sweep (as RWM / NRPT K x B)."""
    for target in T.GMM_SUITE:
        for init in ("reference", "missed"):
            for seed in seeds:
                for method in ("ens", "de"):
                    yield dict(suite="gmm", target=target, method=method, K=K, B=B,
                               warmup=warmup, n=n, seed=seed, init=init, thin=4)


def gmm_de_mix_suite(seeds=(0, 1, 2), K=128, B=16, warmup=4096, n=8192):
    """DE mixture (base step 1 with probability 0.1, else 2.38/sqrt(2D)), same layout as
    gmm_ensemble (16 ensembles x 128 walkers)."""
    for target in T.GMM_SUITE:
        for init in ("reference", "missed"):
            for seed in seeds:
                yield dict(suite="gmm", target=target, method="de_mix", K=K, B=B,
                           warmup=warmup, n=n, seed=seed, init=init, thin=4)


SUITES = {"main": main_suite, "allocation": allocation_suite, "gmm": gmm_suite,
          "gmm_ensemble": gmm_ensemble_suite, "gmm_de_mix": gmm_de_mix_suite}


def key(c, device, dtype, commit, hardware):
    return (c["suite"], c["target"], c["method"], c["K"], c["B"], c["warmup"], c["n"], c["seed"],
            c.get("init", "reference"), c.get("thin", 1), c.get("explorer", "rwm"), str(device),
            str(dtype), commit, hardware)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=list(SUITES) + ["smoke"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    if args.suite == "smoke":
        # warmup 512 = rounds [128, 384]: exercises schedule and preconditioner updates
        cfgs = [dict(suite="smoke", target=tg, method=m, K=8, B=4, warmup=512, n=400, seed=0,
                     init=init)
                for tg in T.SUITE for m in ("nrpt", "rpt", "rwm")
                for init in (["reference", "missed"]
                             if (T.get(tg).indicator is not None or T.get(tg).start_sample is not None)
                             else ["reference"])]
    else:
        cfgs = list(SUITES[args.suite]())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prov = provenance(args.device)
    done = set()
    # resume: skip only successful, clean-tree records of the same device/dtype/commit/hardware;
    # a dirty tree never reuses anything (its code is not identified by the commit)
    if out.exists() and not prov["dirty"]:
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok" and not r.get("dirty", True):
                done.add(key(r, r["device"], r["dtype"], r.get("commit"), r.get("hardware")))
    if prov["dirty"] and args.suite != "smoke":
        print("WARNING: src/ or benchmarks/ has uncommitted changes", flush=True)
    for i, c in enumerate(cfgs):
        if key(c, args.device, dtype, prov["commit"], prov["hardware"]) in done:
            continue
        t0 = time.time()
        try:
            rec = run_one(c, args.device, dtype)
            rec["status"] = "ok"
        except Exception as e:  # record failures instead of dropping them (spec 11)
            rec = dict(c, status="error", error=f"{type(e).__name__}: {e}",
                       device=args.device, dtype=str(dtype))
        rec.update(prov)
        with out.open("a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        print(f"[{i + 1}/{len(cfgs)}] {c['target']} {c['method']} K={c['K']} B={c['B']} "
              f"init={c.get('init')} seed={c['seed']} -> {rec['status']} "
              f"ess_bulk={rec.get('ess_bulk_min', float('nan')):.0f} "
              f"t={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
