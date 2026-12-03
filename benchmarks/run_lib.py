"""Ensemble-explorer benchmark (docs/ENSEMBLE_BENCHMARK_DESIGN.md), built from library calls.

Arms (2048 target-density evaluations per sweep each):
  NRPT(X), K = 32 temperatures x B = 64 ladders, X in {rwm, de, de_mix, stretch};
      ensemble explorers use blocks of W = max(16, 2D) ladders per temperature.
  Untempered(X), C = 2048 chains in ensembles of W = 128, X in {de, de_mix, stretch}.
de_mix = Mixture([(DEMove(gamma0=1, adapt=False), 0.1), (DEMove(), 0.9)]).

Targets, starts ("reference" / "missed"), metrics() and provenance come from benchmarks/run.py,
unchanged. For ensemble arms, chains within an ensemble are dependent: R-hat, ESS and the
bootstrap standard error of the mixture-weight error are recomputed over independent units
(ensemble-mean traces; per-unit responsibilities), and the walker-level values are kept under
*_walkers keys for reference only.

Usage: python benchmarks/run_lib.py {ensemble_gmm,smoke} --out results.jsonl [--device cuda]
Resumable: finished (status ok, clean tree, same commit/device/dtype/hardware) keys are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import run as R  # noqa: E402
import targets as T  # noqa: E402

from nrptorch import NRPT, AdaptationConfig, DEMove, Mixture, RandomWalkMH, StretchMove, Untempered  # noqa: E402
from nrptorch import diagnostics as dg  # noqa: E402

EXPLORERS = ("rwm", "de", "de_mix", "stretch")


def make_explorer(name: str, D: int):
    if name == "rwm":
        return RandomWalkMH(2.38 / math.sqrt(D))
    if name == "de":
        return DEMove()
    if name == "de_mix":
        return Mixture([(DEMove(gamma0=1.0, adapt=False), 0.1), (DEMove(), 0.9)])
    if name == "stretch":
        return StretchMove()
    raise ValueError(name)


def is_ensemble(name: str) -> bool:
    return name in ("de", "de_mix", "stretch")


def nrpt_ensemble_size(D: int) -> int:
    return max(16, 2 * D)


def _rnd(t):
    return [round(float(v), 6) for v in t.reshape(-1)]


def run_arm(cfg: dict, t: T.Target, device, dtype):
    """Returns samples (S, C, D), warmup and sampling wall times, evaluations per sweep,
    ensemble size (or None) and extra record fields."""
    name, seed, init = cfg["explorer"], cfg["seed"], cfg["init"]
    path = R.make_path(t)
    ex = make_explorer(name, t.D)
    extra = {}
    if cfg["method"] == "nrpt":
        K, B = cfg["K"], cfg["B"]
        W = nrpt_ensemble_size(t.D) if is_ensemble(name) else None
        s = NRPT(path, ex, n_temperatures=K, n_ladders=B, ensemble_size=W, device=device, dtype=dtype,
                 seed=seed)
        x0 = R.missed_mode_init(t, B * K, seed, device, dtype).view(B, K, t.D) if init == "missed" else None
        R.sync(device)
        t0 = time.perf_counter()
        st, winfo = s.warmup(s.initialize(x0), cfg["warmup"], adaptation=AdaptationConfig())
        R.sync(device)
        t1 = time.perf_counter()
        res = s.sample(st, cfg["n"], thin=cfg["thin"])
        R.sync(device)
        t2 = time.perf_counter()
        d = res.diagnostics
        extra.update(
            round_trip_rate=d["round_trip_rate"], barrier=d["barrier_estimate"],
            predicted_rt=d.get("predicted_round_trip_rate"),
            edge_rej_min=float(np.nanmin(d["edge_rejection"].numpy())),
            edge_rej_max=float(np.nanmax(d["edge_rejection"].numpy())),
            local_acc_per_slot=_rnd(d["local_accept_rate"][1:]),
            nonfinite_sample=d["nonfinite_local"] + d["nonfinite_exchange"] + d["nonfinite_reference"],
            nonfinite_warmup=sum(winfo["cumulative"][k] for k in
                                 ("nonfinite_local", "nonfinite_exchange", "nonfinite_reference")),
            betas=_rnd(res.state.betas), warmup_barrier=[round(r["barrier"], 4) for r in winfo["rounds"]],
            step_size=_rnd(res.state.step_size))
        acc = d["local_accept_rate"][1:]
        if "component_local_accept_rate" in d:
            extra["component_acc_per_slot"] = [_rnd(r) for r in d["component_local_accept_rate"][1:]]
        evals = B * K
    else:
        C, W = cfg["C"], cfg["W"]
        s = Untempered(path, ex, n_chains=C, ensemble_size=W if is_ensemble(name) else None, device=device,
                       dtype=dtype, seed=seed)
        x0 = R.missed_mode_init(t, C, seed, device, dtype) if init == "missed" else None
        R.sync(device)
        t0 = time.perf_counter()
        st, winfo = s.warmup(s.initialize(x0), cfg["warmup"], adaptation=AdaptationConfig())
        R.sync(device)
        t1 = time.perf_counter()
        res = s.sample(st, cfg["n"], thin=cfg["thin"])
        R.sync(device)
        t2 = time.perf_counter()
        d = res.diagnostics
        extra.update(nonfinite_sample=d["nonfinite_local"], nonfinite_warmup=winfo["cumulative"]["nonfinite_local"],
                     step_size=_rnd(res.state.step_size))
        acc = torch.tensor([d["local_accept_rate"]])
        if "component_local_accept_rate" in d:
            extra["component_acc"] = _rnd(d["component_local_accept_rate"])
        W = W if is_ensemble(name) else None
        evals = C
    extra.update(local_acc_min=float(np.nanmin(acc.numpy())), local_acc_max=float(np.nanmax(acc.numpy())),
                 ensemble_size=W)
    return res, t1 - t0, t2 - t1, evals, extra


def unit_metrics(res, t: T.Target) -> dict:
    """R-hat/ESS over independent ensembles and the unit-bootstrap SE of the weight error."""
    units = res.independent_units().detach().double().cpu()  # (S, E, D)
    S, E, D = units.shape
    out = dict(n_units=E)
    dims = list(range(min(D, R.MAX_COORDS)))
    if E > 1:
        out["rhat_max"] = float(max(dg.rhat(units[:, :, i].numpy()) for i in dims))
    else:
        out["rhat_max"] = None
    out["ess_bulk_min"] = float(min(dg.ess_bulk(units[:, :, i].numpy()) for i in dims))
    if t.responsibilities is not None:
        x = res.samples.detach().double().cpu()
        Sx, C, _ = x.shape
        M = t.truth["weights"].numel()
        r = torch.cat([t.responsibilities(c) for c in x.reshape(-1, D).split(65536)]).view(Sx, C, M)
        W = res.ensemble_size
        per_unit = r.mean(0).view(C // W, W, M).mean(1)
        out["gmm_tv_se"] = R._boot_tv_se(per_unit, t.truth["weights"]) if E > 1 else None
    return out


def run_one(cfg: dict, device, dtype) -> dict:
    t = T.get(cfg["target"])
    torch.manual_seed(0)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    res, tw, ts, eps, extra = run_arm(cfg, t, device, dtype)
    m = R.metrics(res.samples, t)
    if extra["ensemble_size"] is not None:
        u = unit_metrics(res, t)
        for k in ("rhat_max", "ess_bulk_min", "gmm_tv_se"):
            if k in m:
                m[k + "_walkers"] = m[k]
        m.update(u)
    rec = dict(cfg, D=t.D, family=t.family, device=str(device), dtype=str(dtype), t_warmup=tw, t_sample=ts,
               evals_per_sweep=eps, evals_total=eps * (cfg["warmup"] + cfg["n"]),
               peak_mem_mb=(torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None),
               **m, **extra)
    rec["ess_bulk_per_Meval"] = m["ess_bulk_min"] / (eps * cfg["n"] / 1e6)
    return rec


# ------------------------------------------------------------------ suites
def ensemble_gmm_suite(seed=0, warmup=4096, n=8192, thin=4):
    for target in T.GMM_SUITE:
        for init in ("reference", "missed"):
            for ex in EXPLORERS:
                yield dict(suite="ensemble_gmm", target=target, method="nrpt", explorer=ex, K=32, B=64,
                           warmup=warmup, n=n, thin=thin, seed=seed, init=init)
            for ex in ("de", "de_mix", "stretch"):
                yield dict(suite="ensemble_gmm", target=target, method="untempered", explorer=ex, C=2048, W=128,
                           warmup=warmup, n=n, thin=thin, seed=seed, init=init)


def smoke_suite():
    """Every arm on the smallest and largest GMM (D = 2, 32), both starts, a few sweeps;
    warmup 512 = rounds [128, 384] exercises the schedule and preconditioner updates."""
    for target in ("gmm_d2_m4_s6", "gmm_d32_m4_s10"):
        for cfg in ensemble_gmm_suite(warmup=512, n=64, thin=4):
            if cfg["target"] == target:
                yield dict(cfg, suite="smoke")


SUITES = {"ensemble_gmm": ensemble_gmm_suite, "smoke": smoke_suite}


def key(c, prov, device, dtype):
    return (c["suite"], c["target"], c["method"], c["explorer"], c.get("K"), c.get("B"), c.get("C"), c.get("W"),
            c["warmup"], c["n"], c["thin"], c["seed"], c["init"], str(device), str(dtype), prov["commit"],
            prov["hardware"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=list(SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    cfgs = list(SUITES[args.suite]())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prov = R.provenance(args.device)
    done = set()
    if out.exists() and not prov["dirty"]:
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok" and not r.get("dirty", True):
                done.add(key(r, r, r["device"], r["dtype"]))
    if prov["dirty"] and args.suite != "smoke":
        print("WARNING: src/ or benchmarks/ has uncommitted changes", flush=True)
    for i, c in enumerate(cfgs):
        if key(c, prov, args.device, dtype) in done:
            continue
        t0 = time.time()
        try:
            rec = run_one(c, args.device, dtype)
            rec["status"] = "ok"
        except Exception as e:  # record failures instead of dropping them
            rec = dict(c, status="error", error=f"{type(e).__name__}: {e}", device=args.device, dtype=str(dtype))
        rec.update(prov)
        with out.open("a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        print(f"[{i + 1}/{len(cfgs)}] {c['target']} {c['method']}({c['explorer']}) init={c['init']} -> "
              f"{rec['status']} tv={rec.get('gmm_tv', float('nan')):.4f} t={time.time() - t0:.1f}s"
              + (f" ERROR {rec['error']}" if rec["status"] != "ok" else ""), flush=True)


if __name__ == "__main__":
    main()
