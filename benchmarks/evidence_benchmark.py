"""Which log-evidence estimator wins? Stepping stone (forward / reverse) vs thermodynamic
integration (plain / variance-corrected), on targets with an analytic log Z.

All four estimators are computed from the same NRPT run (nrptorch.evidence), so the comparison is
paired. Per run we record every estimate, its MCSE, the truth and the round-trip rate.

Targets (prior N(0, REF^2 I), REF = 3, unless stated):
  gauss_D{4,16,64}  one observation y = 2 per coordinate, likelihood N(y; x, 0.2^2): log Z =
                    D log N(2; 0, REF^2 + 0.2^2).
  mix2_D4, mix4_D4  unnormalized Gaussian-bump likelihood sum_c exp(-|x - c|^2 / (2 0.3^2)), modes at
                    +-2 per axis (2 modes: c = +-2*1; 4 modes: (+-2, +-2, 0, 0)): log Z =
                    log sum_c (2 pi 0.3^2)^(D/2) N(c; 0, (REF^2 + 0.3^2) I).
  trunc_D4          prior N(0, I), likelihood 1{x_0 > 1} (zero on part of the prior): log Z =
                    log Phi(-1). Support mismatch: TI is -inf, reverse SS undefined.
  grouped_D4        two datasets (y = 2 and y = -1) in one grouped run (n_groups = 2), each against
                    its own analytic log Z.
Explorers: 'exact' (exact tempered draws; conjugate Gaussians only: no local-mixing error, only
the estimators' own error remains) and 'rwm' (library default, 1 local step per sweep).
K in {8, 16, 32, 64}; 16 ladders; adaptive warmup 2048 sweeps, then 4000 production sweeps;
20 seeds per cell; float64, CPU.

    .venv/bin/python benchmarks/evidence_benchmark.py --out results/evidence/run.jsonl --targets gauss_D4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nrptorch import NRPT, AdaptationConfig, DiagNormalReference, GeometricPath, RandomWalkMH  # noqa: E402

F64 = torch.float64
REF, Y, S_OBS, S_BUMP = 3.0, 2.0, 0.2, 0.3
KS = (8, 16, 32, 64)
METHODS = ("ss", "ss_reverse", "ti", "ti_corrected")


def lognorm(x, var):
    return -0.5 * x * x / var - 0.5 * math.log(2 * math.pi * var)


def gauss_target(D, y=Y):
    def ll(x):
        return (-0.5 * ((x - y) / S_OBS) ** 2 - math.log(S_OBS * math.sqrt(2 * math.pi))).sum(-1)
    return ll, D * lognorm(y, REF ** 2 + S_OBS ** 2)


def mix_target(D, n_modes):
    if n_modes == 2:
        c = torch.stack([torch.full((D,), 2.0), torch.full((D,), -2.0)]).to(F64)
    else:
        c = torch.zeros(4, D, dtype=F64)
        c[:, 0] = torch.tensor([2.0, 2.0, -2.0, -2.0])
        c[:, 1] = torch.tensor([2.0, -2.0, 2.0, -2.0])

    def ll(x):
        return torch.logsumexp(-0.5 * ((x[:, None, :] - c.to(x)) ** 2).sum(-1) / S_BUMP ** 2, 1)
    v = REF ** 2 + S_BUMP ** 2
    logs = [0.5 * D * math.log(2 * math.pi * S_BUMP ** 2) + sum(lognorm(float(ci), v) for ci in row)
            for row in c]
    return ll, float(torch.logsumexp(torch.tensor(logs, dtype=F64), 0))


class ExactTempered:
    """Exact draws from N(0, REF^2 I) x L^beta for the conjugate Gaussian likelihood (observation y
    per coordinate; per-row y for grouped runs)."""
    name = "exact"
    target_accept = 0.5
    step_size = 1.0

    def __init__(self, y):
        self.y = y  # float or (G,) tensor

    @staticmethod
    def default_step(D):
        return 1.0

    def initial_step_size(self, K, device, dtype):
        return torch.ones(K, device=device, dtype=dtype)

    def draw(self, N, D, generator, device, dtype):
        return (torch.randn(N, D, generator=generator, device=device, dtype=dtype),)

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None):
        (z,) = rand
        b = beta[:, None]
        y = self.y if group is None else self.y.to(x)[group][:, None]
        prec = 1 / REF ** 2 + b / S_OBS ** 2
        out = b * y / S_OBS ** 2 / prec + z / prec.sqrt()
        lq, sc = path.components(out, group)
        n = x.shape[0]
        return out, lq, sc, torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)


def build(target: str, explorer: str):
    """-> (path, explorer object, truths list per group, n_groups, D)."""
    D = int(target.split("_D")[1])
    ref_scale = 1.0 if target.startswith("trunc") else REF
    prior = DiagNormalReference(torch.zeros(D, dtype=F64), torch.full((D,), ref_scale, dtype=F64))
    if target.startswith("gauss"):
        ll, truth = gauss_target(D)
        ex = ExactTempered(Y) if explorer == "exact" else RandomWalkMH(RandomWalkMH.default_step(D))
        return GeometricPath(prior.log_prob, prior.sample, log_likelihood=ll), ex, [truth], 1, D
    if target.startswith("grouped"):
        ys = torch.tensor([Y, -1.0], dtype=F64)

        def ll(x, g):
            return (-0.5 * ((x - ys.to(x)[g][:, None]) / S_OBS) ** 2
                    - math.log(S_OBS * math.sqrt(2 * math.pi))).sum(-1)
        truths = [gauss_target(D, float(y))[1] for y in ys]
        ex = ExactTempered(ys) if explorer == "exact" else RandomWalkMH(RandomWalkMH.default_step(D))
        return (GeometricPath(prior.log_prob, prior.sample, log_likelihood=ll, grouped=True), ex,
                truths, 2, D)
    if explorer == "exact":
        raise ValueError("exact explorer only for gauss_* and grouped_*")
    if target.startswith("mix"):
        ll, truth = mix_target(D, int(target[3]))
    elif target.startswith("trunc"):
        def ll(x):
            return torch.where(x[:, 0] > 1.0, torch.zeros_like(x[:, 0]), torch.full_like(x[:, 0], -math.inf))
        truth = math.log(0.5 * math.erfc(1 / math.sqrt(2)))  # log Phi(-1)
    else:
        raise ValueError(target)
    return (GeometricPath(prior.log_prob, prior.sample, log_likelihood=ll),
            RandomWalkMH(RandomWalkMH.default_step(D)), [truth], 1, D)


def run_one(target, explorer, K, seed, B=16, warmup=2048, n=4000):
    path, ex, truths, G, D = build(target, explorer)
    exact = explorer == "exact"
    smp = NRPT(path, ex, n_temperatures=K, n_ladders=B, n_groups=G, dtype=F64, seed=seed)
    cfg = AdaptationConfig(adapt_step_size=not exact, adapt_precond=not exact)
    t0 = time.perf_counter()
    st, _ = smp.warmup(smp.initialize(), warmup, adaptation=cfg)
    res = smp.sample(st, n, thin=n)
    e = res.evidence
    rows = []
    for g, truth in enumerate(truths):
        pick = (lambda v: v) if G == 1 else (lambda v, g=g: float(v[g]))
        d = res.diagnostics
        rt = d["round_trip_rate"] if G == 1 else float(d["group_round_trip_rate"][g])
        bar = d.get("barrier_estimate") if G == 1 else float(d["group_barrier_estimate"][g])
        row = dict(target=target, explorer=explorer, K=K, seed=seed, group=g, D=D, B=B, warmup=warmup,
                   n=n, truth=truth, round_trip_rate=rt, barrier=bar,
                   support_mismatch=bool(pick(e.support_mismatch)) if G > 1 else bool(e.support_mismatch),
                   seconds=round(time.perf_counter() - t0, 2))
        for m in METHODS:
            row[m] = pick(getattr(e, "log_z_" + m))
            row["mcse_" + m] = pick(getattr(e, "mcse_" + m))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", required=True, help="comma list, e.g. gauss_D4,mix2_D4")
    ap.add_argument("--explorers", default="exact,rwm")
    ap.add_argument("--Ks", default=",".join(map(str, KS)))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["target"], r["explorer"], r["K"], r["seed"]))
    for target in a.targets.split(","):
        for explorer in a.explorers.split(","):
            if explorer == "exact" and not (target.startswith("gauss") or target.startswith("grouped")):
                continue
            for K in map(int, a.Ks.split(",")):
                for seed in range(a.seeds):
                    if (target, explorer, K, seed) in done:
                        continue
                    rows = run_one(target, explorer, K, seed)
                    with out.open("a") as f:
                        for r in rows:
                            f.write(json.dumps(r) + "\n")
                    r = rows[0]
                    print(f"{target} {explorer} K={K} s{seed} truth {r['truth']:.3f} "
                          + " ".join(f"{m} {r[m]:.3f}" for m in METHODS)
                          + f" rt {r['round_trip_rate']:.3f} {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
