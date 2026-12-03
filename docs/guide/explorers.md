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
