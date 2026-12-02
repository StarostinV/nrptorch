# nrptorch

GPU-native nonreversible parallel tempering (NRPT) in PyTorch for continuous
unnormalized densities. Design: [`docs/SPEC.md`](docs/SPEC.md) (v0.1, 2 Dec 2026).

Status: milestones M0-M1 (fixed geometric ladder, exact reference refresh,
batched random-walk Metropolis, deterministic even-odd exchange, round-trip
diagnostics, checkpoint/resume). No adaptation, gradient kernels or compilation
yet. Not benchmarked.

```python
import torch
from nrptorch import NRPT, GeometricPath, RandomWalkMH, DiagNormalReference

prior = DiagNormalReference(torch.zeros(D), torch.ones(D))
path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood)
sampler = NRPT(path, RandomWalkMH(step_size=0.3), n_temperatures=32, n_ladders=8,
               device="cuda", dtype=torch.float32, seed=0)
state = sampler.initialize()
state, warmup_info = sampler.warmup(state, n_sweeps=1000)
result = sampler.sample(state, n_sweeps=5000)
result.samples       # (S, B, D) cold-slot draws, B independent ladders
result.diagnostics   # edge acceptance/rejection, barrier estimate, round trips
torch.save(sampler.checkpoint(result.state), "ckpt.pt")
```

## Contracts

* Densities map `(N, D) -> (N,)`; other shapes raise `ShapeError`. Targets must
  be batch-separable and deterministic.
* `sample_reference(n, *, generator, device, dtype)` returns exact independent
  draws `(n, D)` from the normalized reference, using the given generator.
* Pass `log_likelihood` (score supplied directly; prior as reference) or
  `log_target` (score = log_target - log_reference), not both.
* Beta = 0 is evaluated as `log_q` exactly; a state with `log_q = -inf` has
  tempered density `-inf` at every beta; NaN/+inf proposals and exchange
  ratios are rejected and counted (`nonfinite="raise"` fails at the end of a
  `warmup`/`sample` call).
* One sweep = reference refresh + `n_local_steps` RWM steps at slots 1..K-1,
  then one exchange. Parity alternates across chunks and resume.
  `exchange="reversible"` is the randomized-parity baseline with the same
  local kernel.
* Round-trip count: per label, reference visit -> target visit -> reference
  visit, observed after each exchange; only completed trips count.

## Groups (many independent problems in one run)

`NRPT(..., n_ladders=B, n_groups=G)` with `GeometricPath(..., grouped=True)`:
ladders form G contiguous groups of B/G; the density is called as
`f(x, group)` with an (N,) group index per row (e.g. one dataset per group),
and each group keeps its own betas (G,K), step sizes (G,K) and diagonal
preconditioner (G,K,D), adapted only from its own ladders. Ladders never
interact; G = 1 is the ungrouped sampler (bit-identical).

## Tests

```
pip install -e ".[dev]" && pytest -q
```

`tests/scalar_reference.py` is an independent loop implementation; the
vectorized sweep must reproduce it exactly under supplied randomness.
