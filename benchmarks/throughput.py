"""Throughput microbenchmark: steady-state seconds per sweep and target
evaluations per second as a function of K (temperatures) and B (ladders).

No adaptation and no sample storage: initialize, 20 untimed sweeps, then
``n_timed`` sweeps between CUDA synchronizations. Evaluations per sweep =
B * (1 + L*(K-1)) with L = 1, i.e. B*K.

Targets: a cheap 16-D Gaussian and an expensive MLP-perturbed Gaussian
(D = 16, 4 hidden layers of width 1024, fixed random weights, ~3.2M params,
~6.4 MFLOP per evaluation) standing in for a neural density estimator.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import targets as T  # noqa: E402
from run import make_path, provenance, sync  # noqa: E402

from nrptorch import NRPT, DiagNormalReference, GeometricPath, RandomWalkMH  # noqa: E402


class MLPDensity(torch.nn.Module):
    def __init__(self, D=16, width=1024, depth=4, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dims = [D] + [width] * depth + [1]
        self.layers = torch.nn.ModuleList()
        for a, b in zip(dims[:-1], dims[1:]):
            lin = torch.nn.Linear(a, b)
            with torch.no_grad():
                lin.weight.copy_(torch.randn(b, a, generator=g) / math.sqrt(a))
                lin.bias.zero_()
            self.layers.append(lin)
        self.requires_grad_(False)

    def forward(self, x):
        h = x
        for lin in self.layers[:-1]:
            h = torch.tanh(lin(h))
        return -0.5 * (x ** 2).sum(-1) + 0.1 * self.layers[-1](h).squeeze(-1)


def mlp_path(device, dtype, D=16):
    net = MLPDensity(D).to(device=device, dtype=dtype)
    ref = DiagNormalReference(torch.zeros(D, dtype=torch.float64), torch.full((D,), 2.0, dtype=torch.float64))
    return GeometricPath(ref.log_prob, ref.sample, log_target=net), D


def time_config(path, D, K, B, device, dtype, n_timed):
    s = NRPT(path, RandomWalkMH(0.3), n_temperatures=K, n_ladders=B, device=device, dtype=dtype, seed=0)
    st = s.initialize()
    for _ in range(20):
        st = s.sweep(st)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(n_timed):
        st = s.sweep(st)
    sync(device)
    dt = (time.perf_counter() - t0) / n_timed
    return dict(K=K, B=B, D=D, sec_per_sweep=dt, evals_per_sweep=B * K, evals_per_s=B * K / dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    dev = args.device
    prov = provenance(dev)
    grid = [(K, B) for K in (8, 16, 32, 64, 128, 256) for B in (1, 4, 16, 64)]
    if dev == "cpu":
        grid = [(K, B) for K in (8, 32, 128) for B in (1, 4, 16)]
    if prov["dirty"]:
        print("WARNING: src/ or benchmarks/ has uncommitted changes", flush=True)
    with open(args.out, "a") as f:
        for tname in ("gauss_iso_16", "mlp_16"):
            if tname == "mlp_16":
                path, D = mlp_path(dev, dtype)
            else:
                t = T.SUITE[tname]()
                path, D = make_path(t), t.D
            for K, B in grid:
                n_timed = 200 if tname == "gauss_iso_16" else 50
                try:
                    rec = time_config(path, D, K, B, dev, dtype, n_timed)
                    rec["status"] = "ok"
                except torch.cuda.OutOfMemoryError as e:
                    rec = dict(K=K, B=B, D=D, status="oom", error=str(e)[:200])
                    torch.cuda.empty_cache()
                rec.update(target=tname, device=dev, dtype=args.dtype, **prov)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(tname, K, B, rec.get("sec_per_sweep"), rec.get("evals_per_s"), flush=True)


if __name__ == "__main__":
    main()
