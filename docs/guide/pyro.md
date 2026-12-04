# Pyro models

`nrptorch.pyro.NRPTPyro` samples the posterior of an ordinary
[Pyro](https://pyro.ai) model with NRPT, the way `pyro.infer.MCMC(NUTS(model))`
does. It is aimed at posteriors that a single local chain cannot cover: label
switching, sign and permutation symmetries, mixtures, multimodal likelihoods.
Install the extra:

```
pip install "nrptorch[pyro]"
```

```python
--8<-- "docs/examples/pyro_mixture.py"
```

Output of this example (CPU):

```
P(mu[0] > mu[1]) per ladder: [0.45 0.48 0.48 0.48 0.57 0.48 0.48 0.46] (exact 0.5)
```

Every ladder visits both labellings of the mixture.

![NUTS and NRPT on the label-switching mixture](../figures/fig_pyro_label_switching.png)

**NRPT against NUTS on this model** (200 observations, script
[`examples/pyro_label_switching.py`](https://github.com/StarostinV/nrptorch/blob/main/examples/pyro_label_switching.py)):

* Each of 4 NUTS chains (`pyro.infer.MCMC`, 1000 warmup and 2000 draws each)
  had **0.00** of its draws with μ₁ > μ₂: all four stayed in the same labelling.
* The 8 NRPT ladders (16 temperatures, 1000 warmup and 2000 sweeps) had
  0.45–0.57, pooled 0.485, against the exact 0.5.
* The run times, 44 s for NUTS and 12 s for NRPT on CPU, are for information
  only. This demonstrates label mixing, not an equal-budget efficiency
  comparison.

## How a Pyro model becomes a path

* **Prior to posterior.** The tempering path runs from the model's prior,
  which serves as the exact reference and is drawn by running the model
  forward, to the posterior: `π_β ∝ prior × likelihood^β`. `result.log_evidence`
  is therefore the log marginal likelihood of the model (see
  [Log-evidence](evidence.md)).
* **Unconstrained space.** Latent sites are mapped to R^D with Pyro's own
  transforms, the ones NUTS uses. Each transform is built from the site's
  support during the run, so supports that depend on other latents
  (`z ~ Uniform(0, a)`) are mapped correctly.
* **Batching.** NRPT evaluates thousands of states per call. The adapter wraps
  the model in an extra outer `pyro.plate`, the mechanism of
  `Trace_ELBO(vectorize_particles=True)`, so a model that declares its plates
  is evaluated in one batched call. At construction, the batched densities are
  checked against a per-state loop. A model that broadcasts incorrectly is
  rejected with an error. `vectorize=False` uses the loop for any model.
* **Explorers.** `explorer=` accepts the same names and objects as
  [`nrptorch.sample`](sample.md), including the ensemble moves (`"stretch"`,
  `"de"`) and mixtures of moves.

## Validation and invalid states

Pyro's distribution validation stays on, so the model has the same semantics
as under NUTS. Where NUTS would raise an error, NRPT scores the state instead:
* a state with an invalid parameter or an unmasked observation outside its
  support gets log-likelihood −∞;
* batches containing such states are split until the invalid states are
  isolated;
* such states are counted in `result.diagnostics["invalid_states"]`, with a
  warning.

Masked observations (`poutine.mask`, `.mask()`) outside their support do not
count against a state.

## Scope (version 1)

Supported: continuous latent sites with exact, normalized priors.

Rejected with an error:
* discrete latent sites (marginalize them in the model, as in the example's
  mixture likelihood);
* scaled or masked latent priors (`poutine.scale`, masks, `obs_mask`
  imputation);
* `Delta` or improper latent priors;
* subsampling plates;
* model structure that changes between runs.

Shared with NUTS, because both use the same transforms: a latent whose
distribution declares a wider support than it has is explored on the declared
support.
