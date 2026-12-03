# One-call sampling

`nrptorch.sample` runs the whole pipeline (path, explorer, initialization,
adaptive warmup, production sweeps) and returns the draws with a diagnostic
report. It wraps the classes described in the rest of this guide and adds no
algorithm of its own. Use the classes directly when you need checkpoints
during warmup, custom adaptation rounds, or grouped targets.

```python
--8<-- "docs/examples/sample.py"
```

## Inputs

* **Bayesian use:** `sample(log_likelihood, prior)`. The path runs from the
  prior to the posterior, and `Result.log_evidence` is the log marginal
  likelihood (see [Log-evidence](evidence.md)).
* **General use:** `sample(log_target=f, reference=q)` with a normalized,
  exactly sampleable reference `q`.
* **`prior` / `reference`:** either a `torch.distributions.Distribution` whose
  `batch_shape + event_shape` is `(D,)` and whose support is all of R^D, or an
  object with `log_prob(x)` and `sample(n, *, generator, device, dtype)` such as
  `nrptorch.DiagNormalReference`. Bounded parameters must be reparametrized
  first, for example by sampling a log-scale. A torch distribution draws from
  the global random number generator, so `sample` seeds it from the sampler's
  generator with the global state forked: runs are reproducible, and the
  caller's random state does not change.
* **`log_likelihood` / `log_target`:** `(N, D) -> (N,)`, evaluated on whole
  batches of states.
* **`explorer`:** `"rwm"` (default), `"mala"`, `"hmc"`, `"stretch"`, `"de"`, or
  an explorer object (see [Local explorers](explorers.md)). The ensemble
  explorers `"stretch"` and `"de"` move `ensemble_size` ladders together
  (default 2D walkers). `n_ladders` then defaults to 4 ensembles, and
  R-hat/ESS use the ensemble means (`Result.units`).
* **Run length:** `warmup` adaptive sweeps, then `n_samples` production sweeps,
  keeping every `thin`-th draw. `n_temperatures` defaults to 32 and
  `n_ladders` to 8.

## The result

| Attribute | Content |
|---|---|
| `samples` | `(S, n_ladders, D)` draws at the target temperature |
| `log_evidence` | the primary estimate of log Z (stepping stone) |
| `evidence` | all four log-evidence estimators with their MCSEs (see [Log-evidence](evidence.md)) |
| `diagnostics` | the sampler's summary of the production sweeps: round trips, swap rejection per pair of temperatures, barrier, non-finite counts |
| `coordinate_summary` | per coordinate: bulk and tail ESS, R-hat across independent units |
| `summary()` / `print(result)` | the run-level numbers, a per-coordinate table and the warnings |
| `warnings` | the list below; empty when nothing applies |
| `to_arviz(names)` | ArviZ data with one chain per ladder (requires `arviz`) |
| `sampler`, `state` | continue with `result.sampler.sample(result.state, n)` or checkpoint |

## Warnings

Each warning comes from a diagnostic the sampler already computes. It is added
to `Result.warnings` and, unless `warn=False`, is also issued as a Python
`RuntimeWarning`. The thresholds are module constants in `nrptorch.api`.

| Condition | Threshold | Meaning |
|---|---|---|
| R-hat across independent units | > 1.01 (`RHAT_MAX`) | the ladders disagree: run longer, or some ladders have not visited all modes |
| bulk ESS | < 100 (`ESS_MIN`) | too few effective draws for stable estimates |
| fewer than 2 independent units | | R-hat and the evidence standard error are unavailable |
| round-trip rate | = 0 | no replica travelled from the reference to the target and back |
| swap rejection on some pair of temperatures | > 0.9 (`EDGE_REJECTION_MAX`) | the ladder is too coarse there: add temperatures |
| non-finite densities | > 0 | NaN or +inf densities were met and rejected |
| forward and reverse stepping stone differ | by more than max(1, 3 × MCSE) | poor overlap between temperatures or too few sweeps: the evidence estimate is not yet reliable |

No warning does not prove convergence. R-hat and ESS cannot detect a mode that
no ladder has visited (see [Diagnostics](diagnostics.md)).
