# Stan models and posteriordb

`nrptorch.stan` runs NRPT on models written in Stan, through
[BridgeStan](https://roualdes.github.io/bridgestan/), and loads the posteriors
of [posteriordb](https://github.com/stan-dev/posteriordb) together with their
reference draws. Install the extra and a C++ toolchain:

```
pip install "nrptorch[stan]"
```

```python
--8<-- "docs/examples/stan_posteriordb.py"
```

Output of this example (CPU, 8 ladders × 16 temperatures):

```
posterior means (NRPT):      [6.21 5.06 4.04]
posterior means (reference): [6.15 4.94 3.91]
```

## How a Stan model becomes a path

* **Space.** `StanDensity` evaluates BridgeStan's log density on Stan's
  unconstrained parameter space, with the change-of-variables Jacobian and all
  normalizing constants. This is nrptorch's convention: densities on R^D, with
  constraints handled by reparametrization. The evidence of such a run is the
  log marginal likelihood of the model.
* **Reference.** A Stan program does not separate prior and likelihood, so
  `stan_path(density, reference)` builds the path with `log_target=` and a
  reference you choose. The reference must cover R^D. Its width decides which
  modes the hot temperatures can reach. Use `DiagNormalReference`, or
  `MultivariateNormalReference` for a full covariance, for example a Gaussian
  fitted to a pilot run and widened.
* **Evaluation.** Densities are evaluated on the CPU in float64, one row at a
  time inside BridgeStan, spread over a thread pool. Samplers on the GPU can use
  them at the cost of the transfers. Gradients for MALA and HMC come from Stan's
  autodiff.

## Contract

* Where Stan raises or returns a non-finite value (outside the support, or a
  numerical failure), the value is −∞ and the gradient zero.
* A finite value with a failed gradient is kept, and the gradient is NaN, so
  gradient explorers reject and count it rather than mistaking it for zero
  density.
* Only first derivatives are provided.
* `from_posteriordb` always compiles with `STAN_THREADS=true` into a
  content-addressed cache (`NRPTORCH_STAN_CACHE`). Builds run in a subprocess
  with a clean environment and a pinned compiler. Do not mix threaded and
  default builds of any model in one process. On default builds every native
  call is serialized.

## Comparing with posteriordb's reference

`from_posteriordb(name)` returns `(density, reference)`. `reference` is `None`
when posteriordb has no reference posterior for the model; otherwise it is a
dict with:

* `names` and `draws`;
* `comparable`: the names that are parameters or transformed parameters, so
  they can be computed from sampler output;
* `unconstrained`: the reference draws in the sampler's space, when every
  sampled parameter is covered.

`density.to_names(u, reference["comparable"])` maps sampler output to the same
quantities.
