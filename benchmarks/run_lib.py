"""Ensemble-explorer benchmark (docs/design/ENSEMBLE_BENCHMARK_DESIGN.md), built from library calls.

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
            edge_rejection=_rnd(d["edge_rejection"]),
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


WALKER_FIELDS = ("rhat_max", "ess_bulk_min", "ess_tail_min", "ess_mean_min", "n_invalid_coords", "gmm_tv_se",
                 "gmm_frac_chains_all", "w_se", "ind_ess", "frac_switch")


def unit_metrics(res, t: T.Target) -> dict:
    """Diagnostics over independent ensembles (ensemble-mean traces): R-hat, bulk/tail/mean ESS,
    their validity count, and the unit-bootstrap SE of the weight error. NaN-propagating, as
    metrics(): an undefined coordinate makes the minimum/maximum NaN."""
    units = res.independent_units().detach().cpu().double()  # (S, E, D)
    S, E, D = units.shape
    out = dict(n_units=E)
    dims = list(range(min(D, R.MAX_COORDS)))
    eb = np.array([dg.ess_bulk(units[:, :, i].numpy()) for i in dims])
    et = np.array([dg.ess_tail(units[:, :, i].numpy()) for i in dims])
    em = np.array([dg.ess_mean(units[:, :, i].numpy()) for i in dims])
    rh = np.array([dg.rhat(units[:, :, i].numpy()) for i in dims]) if E > 1 else None
    out.update(ess_bulk_min=float(np.min(eb)), ess_tail_min=float(np.min(et)), ess_mean_min=float(np.min(em)),
               rhat_max=float(np.max(rh)) if rh is not None else None)
    ok = np.isfinite(eb) & np.isfinite(et) & np.isfinite(em) & (np.isfinite(rh) if rh is not None else True)
    out["n_invalid_coords"] = int((~ok).sum())
    if t.responsibilities is not None:
        x = res.samples.detach().cpu().double()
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
    m = R.metrics(res.samples.cpu(), t)  # CPU copy first: no float64 duplicate on the GPU
    if extra["ensemble_size"] is not None:
        # walkers of one ensemble are dependent: keep walker-level values only under *_walkers
        for k in WALKER_FIELDS:
            if k in m:
                m[k + "_walkers"] = m.pop(k)
        m.update(unit_metrics(res, t))
    rec = dict(cfg, D=t.D, family=t.family, device=str(device), dtype=str(dtype), t_warmup=tw, t_sample=ts,
               evals_per_sweep=eps, evals_total=eps * (1 + cfg["warmup"] + cfg["n"]),  # incl. initialization
               peak_mem_mb=(torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None),
               **m, **extra)
    rec["ess_bulk_per_Meval"] = m["ess_bulk_min"] / (eps * cfg["n"] / 1e6)
    rec["config"] = dict(cfg)  # canonical run identity (metrics add fields such as C to the record)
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


CONFIG_FIELDS = ("suite", "target", "method", "explorer", "K", "B", "C", "W", "warmup", "n", "thin", "seed", "init")


def key(cfg, prov, device, dtype):
    """Run identity: the queued configuration (never metric fields) plus device, dtype, code and
    runtime versions."""
    return (tuple(cfg.get(f) for f in CONFIG_FIELDS) + (str(device), str(dtype))
            + tuple(prov.get(f) for f in ("commit", "hardware", "torch", "cuda")))


def load_done(out: Path) -> set:
    """Keys of finished clean runs. A truncated last line (interrupted write) is moved to
    <out>.partial and removed; a malformed line anywhere else is an error."""
    lines = out.read_text().splitlines(keepends=True)
    done = set()
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise RuntimeError(f"{out}: malformed record on line {i + 1} (not the last line)")
            out.with_suffix(out.suffix + ".partial").write_text(line)
            out.write_text("".join(lines[:-1]))
            print(f"removed a truncated last record (saved to {out}.partial)", flush=True)
            break
        if r.get("status") == "ok" and not r.get("dirty", True) and "config" in r:
            done.add(key(r["config"], r, r["device"], r["dtype"]))
    text = out.read_text()
    if text and not text.endswith("\n"):  # valid last record without its newline: restore it
        with out.open("a") as f:
            f.write("\n")
    return done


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
    import nrptorch
    prov = dict(R.provenance(args.device), nrptorch_file=nrptorch.__file__)
    print(f"nrptorch imported from {nrptorch.__file__}; commit {prov['commit']} dirty={prov['dirty']}", flush=True)
    done = load_done(out) if out.exists() and not prov["dirty"] else set()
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
            rec = dict(c, status="error", error=f"{type(e).__name__}: {e}", device=args.device, dtype=str(dtype),
                       config=dict(c))
        rec.update(prov)
        with out.open("a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        print(f"[{i + 1}/{len(cfgs)}] {c['target']} {c['method']}({c['explorer']}) init={c['init']} -> "
              f"{rec['status']} tv={rec.get('gmm_tv', float('nan')):.4f} t={time.time() - t0:.1f}s"
              + (f" ERROR {rec['error']}" if rec["status"] != "ok" else ""), flush=True)


if __name__ == "__main__":
    main()
