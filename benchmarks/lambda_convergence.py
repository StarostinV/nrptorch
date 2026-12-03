"""Round-trip rate vs ladder size: NRPT converges to 1/(2 + 2 Lambda), reversible PT decays to 0.

Syed, Bouchard-Cote, Deligiannidis & Doucet (2022, JRSSB), under efficient local exploration
(ELE: the energy at each temperature is redrawn independently between exchanges) and an
equal-rejection ladder with N = K - 1 edges, r = Lambda / N each:

    NRPT (DEO):              tau = 1 / (2 + 2 N r / (1 - r))   -> 1 / (2 + 2 Lambda)
    reversible (random parity): tau = 1 / (2 N + 2 N r / (1 - r))    -> 0 like 1 / (2 N + 2 Lambda)

General edges: replace N r / (1 - r) by E = sum_i r_i / (1 - r_i). The reversible formula follows
from the label's index process, a birth-death chain with up/down probabilities (1 - r_i) / 2 and
uniform stationary law: E[T_0->N] + E[T_N->0] = 2 (N + 1) sum_i 1 / (1 - r_i), times N + 1 labels.

tau = completed round trips per sweep per ladder (library convention, Diagnostics.summary).

Two settings, each over K in {3, 5, 9, ..., 257}, both exchange schemes, 3 seeds:
  exact  - gauss_iso(4) target with an exact tempered explorer: ELE holds exactly, so the
           measured rates test the exchange/round-trip machinery against the formulas;
  rwm    - the animation's 2-D 4-mode Gaussian mixture with the library's adaptive RWM
           explorer (n_local_steps L): ELE only approximately.
Every run adapts its own ladder (equal-barrier schedule, library default warmup). Warmup
resets the round-trip state machine; a label's trip state depends only on its history since
its last visit to slot 0, so it is exact once every label has visited slot 0. Burn-in therefore
runs (unrecorded, in chunks of 256 sweeps) until every label of every ladder has visited slot 0,
then as many sweeps again to let positions mix; sample() carries the trip state across calls.
The run then measures tau over n sweeps. Lambda per setting = mean barrier estimate of the NRPT runs at the
largest K (the sum of edge rejections converges to Lambda as K grows).

    .venv/bin/python benchmarks/lambda_convergence.py --setting exact --out docs/results/lambda.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import targets as T  # noqa: E402
from nrptorch import NRPT, AdaptationConfig, RandomWalkMH  # noqa: E402
from run import make_path, provenance  # noqa: E402

KS = (3, 5, 9, 17, 33, 65, 129, 257)


class ExactGaussianTempered:
    """Exact independent draws from the tempered law q^(1-beta) p^beta for a N(0, ref^2) reference
    and an isotropic N(mu, s^2) target: Gaussian with precision (1-beta)/ref^2 + beta/s^2 and mean
    beta mu / s^2 / precision. A Gibbs-type kernel, invariant for pi_beta, always accepted."""

    name = "exact"
    target_accept = 0.5  # unused by the kernel; adaptation needs a value

    def __init__(self, mu: float, s: float, ref: float):
        self.mu, self.s, self.ref = mu, s, ref
        self.step_size = 1.0

    @staticmethod
    def default_step(D: int) -> float:
        return 1.0

    def initial_step_size(self, K, device, dtype):
        return torch.ones(K, device=device, dtype=dtype)

    def draw(self, N, D, generator, device, dtype):
        return (torch.randn(N, D, generator=generator, device=device, dtype=dtype),)

    def kernel(self, path, x, log_q, score, beta, step, precond_diag, rand, group=None):
        (z,) = rand
        b = beta[:, None]
        prec = (1 - b) / self.ref ** 2 + b / self.s ** 2
        mean = b * self.mu / self.s ** 2 / prec
        y = mean + z / prec.sqrt()
        lq, sc = path.components(y, group)
        n = x.shape[0]
        return (y, lq, sc, torch.ones(n, dtype=torch.bool, device=x.device),
                torch.zeros(n, dtype=torch.bool, device=x.device))


def theory(N: int, lam: float) -> tuple[float, float]:
    r = lam / N
    e = N * r / (1 - r)
    return 1.0 / (2 + 2 * e), 1.0 / (2 * N + 2 * e)


def run_one(setting, K, exchange, seed, B, warmup, n, L):
    if setting == "exact":
        t = T.gauss_iso(4)
        mu, s, ref = 2.0, 0.2, float(t.ref_scale[0])
        ex = ExactGaussianTempered(mu, s, ref)
        cfg = AdaptationConfig(adapt_step_size=False, adapt_precond=False)
    else:
        t = T.gmm(2, 4, 10, seed=2007)
        ex = RandomWalkMH(RandomWalkMH.default_step(t.D))
        cfg = AdaptationConfig()
    smp = NRPT(make_path(t), ex, n_temperatures=K, n_ladders=B, n_local_steps=L,
               exchange=exchange, device="cpu", dtype=torch.float64, seed=seed)
    t0 = time.perf_counter()
    st = smp.initialize()
    st, winfo = smp.warmup(st, warmup, adaptation=cfg)
    N = K - 1
    burn = 0
    while not bool((st.diagnostics.trip_state > 0).all()):
        st = smp.sample(st, 256, thin=256).state  # draws unused: only diagnostics matter
        burn += 256
        if burn > 50 * n:
            raise RuntimeError(f"labels did not all reach slot 0 within {burn} sweeps")
    st = smp.sample(st, burn, thin=burn).state
    burn *= 2
    n_meas = max(n, 4 * N * N) if exchange == "reversible" else n  # ~2 reversible trip times
    res = smp.sample(st, n_meas, thin=n_meas)
    d = res.diagnostics
    r = d["edge_rejection"].double()
    e = float((r / (1 - r)).sum())
    return dict(setting=setting, target=t.name, K=K, N=N, exchange=exchange, seed=seed, B=B, L=L,
                warmup=warmup, n=n, n_meas=n_meas, round_trips=int(d["round_trips_per_ladder"].sum()),
                round_trip_rate=d["round_trip_rate"], barrier=d["barrier_estimate"],
                # ELE formulas with the measured (not equalized) edge rejections
                pred_deo=1.0 / (2 + 2 * e), pred_rev=1.0 / (2 * N + 2 * e), burn=burn,
                edge_rej_min=float(r.min()), edge_rej_max=float(r.max()),
                local_acc_mean=float(d["local_accept_rate"][1:].mean()),
                warmup_barrier=[round(x["barrier"], 4) for x in winfo["rounds"]],
                seconds=round(time.perf_counter() - t0, 2), **provenance("cpu"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=("exact", "rwm"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=4096)
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--L", type=int, default=1)
    ap.add_argument("--Ks", default=",".join(map(str, KS)))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.L < 1:
        raise SystemExit("--L must be >= 1 (L = 0 bypasses the explorer)")
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["setting"], r["L"], r["K"], r["exchange"], r["seed"], r["n"], r["B"], r["warmup"]))
    for K in map(int, a.Ks.split(",")):
        for seed in range(a.seeds):
            for exchange in ("deo", "reversible"):
                if (a.setting, a.L, K, exchange, seed, a.n, a.B, a.warmup) in done:
                    continue
                rec = run_one(a.setting, K, exchange, seed, a.B, a.warmup, a.n, a.L)
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{a.setting} L={a.L} K={K:3d} {exchange:10s} s{seed} tau={rec['round_trip_rate']:.5f} "
                      f"pred_deo={rec['pred_deo']:.5f} pred_rev={rec['pred_rev']:.5f} "
                      f"Lam={rec['barrier']:.3f} {rec['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
