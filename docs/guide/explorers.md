# Local explorers

An explorer is the kernel that moves a replica at a fixed temperature. The
explorer is the second argument of `NRPT`. Three are provided.

| Explorer | Gradients | Target acceptance | Default step for dimension D |
| --- | --- | --- | --- |
| `RandomWalkMH(step_size)` | no | 0.234 | 2.38 / sqrt(D) |
| `MALA(step_size)` | yes | 0.574 | 1.65 / D^(1/6) |
| `HMC(step_size, n_leapfrog=8, jitter=True)` | yes | 0.8 | 1 / (n_leapfrog * D^(1/4)) |

`step_size` is a scalar, or a sequence of K values (one per temperature). It is
the initial value: with `adapt_local=True` warmup tunes it per temperature
towards the target acceptance. The "default step" column is the value warmup
resets step sizes to after each preconditioner update.

`NRPT(..., n_local_steps=L)` applies `L` explorer steps per sweep (default 1).
Slot 0 is never explored; it is refreshed from the reference.

## Preconditioning

All explorers use the adapted diagonal preconditioner `M` (a per-temperature,
per-coordinate proposal variance). RWM proposes
`x + step * sqrt(M) * z`. MALA is the preconditioned Langevin proposal with the
full asymmetric Metropolis-Hastings ratio. HMC uses the inverse of `M` as the
mass matrix.

## RandomWalkMH

Needs only density values. Use it as the default, and as the baseline against
which any other explorer should be compared. The benchmarks in this
documentation use RWM.

## MALA and HMC

```python
--8<-- "docs/examples/explorers.py"
```

Output (values vary):

```
mala samples (256, 8, 4) mean local accept (slots 1..K-1) 0.57 nonfinite_local 0
hmc samples (256, 8, 4) mean local accept (slots 1..K-1) 0.81 nonfinite_local 0
```

### How gradients are computed

* Gradients are recomputed at every step, not cached. One autograd call is made
  on a detached copy of the states inside `torch.enable_grad()`, so the
  sampler's own bookkeeping keeps no graph.
* The tempered log density `log q + beta * s` is differentiated, so the
  reference and the likelihood or target must be differentiable in `x`.
* The target must be batch-separable: the gradient of the sum over rows is
  used as the per-row gradient.
* Where the density or its gradient is not finite, the gradient is set to zero
  and the move is rejected and counted in `nonfinite_local`.
* MALA evaluates the density and gradient at the current state and at the
  proposal. HMC with `n_leapfrog = L` costs `L + 1` gradient evaluations per
  step.

### grad_chunk

`GeometricPath(..., grad_chunk=n)` evaluates the gradient in chunks of `n`
rows. Each chunk's autograd graph is freed before the next, which bounds
memory when the density is expensive. The result is the same for
batch-separable targets. The default (`None`) differentiates all rows at
once.

### HMC trajectory length

With `jitter=True` the number of leapfrog steps is drawn uniformly from
`ceil(L/2)..L` each sweep. The same length is used for every row in the sweep
and does not depend on the state. A trajectory with an energy error above 1000
or a non-finite energy is rejected and flagged as a divergence, which shows up
in `nonfinite_local`.

`n_leapfrog` and `jitter` change the transition, so checkpoints record them
and `restore` refuses a mismatch.

## Ensemble explorers: StretchMove and DEMove

Ensemble moves propose new states from the positions of other walkers at the
same temperature, so they adapt to the target's scale and correlations without
a preconditioner:

* `StretchMove(a=2.0)` is the affine-invariant stretch move of emcee (Goodman
  and Weare, 2010).
* `DEMove(gamma0=None, sigma=1e-5, adapt=True)` is the differential-evolution
  move (ter Braak, 2006). Its step is `step * gamma0 * (c_b - c_a)`, with
  `gamma0` defaulting to 2.38/sqrt(2D) and `step` tuned in warmup.

With an ensemble explorer, `NRPT(..., ensemble_size=W)` groups every W
consecutive ladders into an ensemble: at each temperature, the W replicas of the
block are the walkers. W must be even, at least 2D (each half must span the
space), and divide the ladders per group. Ladders of one ensemble are dependent,
so R-hat, ESS and the evidence MCSE use whole ensembles as independent units
(`SampleResult.independent_units()`). `nrptorch.sample(..., explorer="stretch")`
or `"de"` sets W = max(2D, 4) and 4 ensembles by default.

## Combining moves: Mixture and Cycle

* `Mixture([(move_1, w_1), (move_2, w_2), ...])` applies one randomly chosen
  move per unit and call, with probabilities proportional to the weights.
* `Cycle([move_1, move_2, ...])` applies every move in order.

Each component keeps its own step size, target acceptance and `adapt` flag; the
diagonal preconditioner is shared. A combination containing an ensemble move is
itself an ensemble explorer. Example: DE with a fixed scale of 1 on 10% of the
calls, which proposes jumps between modes (ter Braak, 2006), and tuned DE
otherwise.

## The untempered baseline

`Untempered(path, explorer, n_chains)` runs the same explorers, with the same
adaptation, at β = 1 only. It is the baseline for "NRPT(X) against X" at equal
cost (B·K chains for B ladders × K temperatures).

```python
--8<-- "docs/examples/ensembles.py"
```

The ensemble explorers are new in 0.2.0. A first one-seed screen on Gaussian
mixtures is in `docs/results/ensemble_gmm.jsonl`
([benchmark design](https://github.com/StarostinV/nrptorch/blob/main/docs/design/ENSEMBLE_BENCHMARK_DESIGN.md)).
Recommendations on when to prefer them will follow its replication.

## Writing your own

An explorer is an object with attributes `name` and `target_accept` and methods
`initial_step_size(K, device, dtype)`, `draw(N, D, generator, device, dtype)`
(all randomness for one step) and
`kernel(path, x, log_q, score, beta, step, precond_diag, rand, group=None)`
(returning the new `x, log_q, score`, a boolean accept mask and a boolean
non-finite mask). If it has `default_step(D)` warmup uses it; if it has
`config()` the result is stored in checkpoints. The kernel must leave the
tempered density invariant. See `RandomWalkMH` in
[the API reference](../api/explorers.md) for a complete example.
