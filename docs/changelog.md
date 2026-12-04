# What's new

## 0.2.0 (in development)

* **One-call interface.** `nrptorch.sample(log_likelihood, prior)` runs the
  whole pipeline and returns draws, a summary table, warnings for runs that
  should not be trusted, and an ArviZ export. See
  [One-call sampling](guide/sample.md).
* **Log-evidence from every run.** The library computes stepping stone (the
  default), reverse stepping stone, and plain and variance-corrected
  thermodynamic integration from the cached scores, at no extra density
  evaluations. Each estimate has a jackknife MCSE over independent ladders, and
  the statistics can be merged across calls. A benchmark against analytic
  answers decides the default. See [Log-evidence](guide/evidence.md).
* **Ensemble explorers and kernel combinations.** `StretchMove` and `DEMove`
  (walkers across ladders), `Mixture` and `Cycle` with per-component tuning,
  and the `Untempered` baseline sampler. See [Local explorers](guide/explorers.md).
* **Pyro models.** `nrptorch.pyro.NRPTPyro(model, model_args)` samples an
  ordinary Pyro model's posterior (continuous latents) with NRPT. It runs from
  the prior to the posterior in Pyro's unconstrained space, evaluates batches
  with a check against a per-state loop, scores invalid states the way Pyro's
  validation defines them, and reports the log marginal likelihood (extra
  `nrptorch[pyro]`). On a label-switching mixture, every NRPT ladder visits both
  labellings, while all four NUTS chains stay in one. See
  [Pyro models](guide/pyro.md).
* **Stan models and posteriordb.** `nrptorch.stan` provides `StanDensity`,
  `stan_path` and `from_posteriordb` (extra `nrptorch[stan]`), plus
  `MultivariateNormalReference` for full-covariance references. See
  [Stan models and posteriordb](guide/stan.md).
* Checkpoint format version 6; version-5 checkpoints still load.

## 0.1.1

Documentation-only release: the README explains tempering and nonreversible
swaps, and the benchmarks page states every result's setup.

## 0.1.0

First release: nonreversible parallel tempering with deterministic even/odd
swaps and exact reference refresh; adaptive temperature schedules, step sizes
and preconditioner; RWM, MALA and HMC explorers; many posteriors per run;
diagnostics; exact checkpoints.
