# Log-evidence

Every production run also estimates the normalizing constant of the target,
relative to the reference:

```
log Z = log ∫ q(x) exp(s(x)) dx
```

With the prior as the reference (`log_likelihood=`), this is the log marginal
likelihood, the quantity used for Bayesian model comparison. With `log_target=`
it is `log(Z_target / Z_reference)`.

```python
--8<-- "docs/examples/evidence.py"
```

## The estimator

NRPT already caches the score `s(x)` of every replica at every temperature, so
the evidence costs no extra density evaluations. The library uses the
stepping-stone identity along the ladder `0 = β_0 < ... < β_{K-1} = 1`:

```
log Z = Σ_i log E_{π_{β_i}} [ exp((β_{i+1} − β_i) s(x)) ]            (forward)
−log Z = Σ_i log E_{π_{β_{i+1}}} [ exp(−(β_{i+1} − β_i) s(x)) ]      (backward)
```

Each expectation is estimated from the replicas at that temperature after
every production sweep of `NRPT.sample`. All sweeps count, regardless of
`thin`. The estimate is reported in the sample diagnostics:

| Key | Content |
|---|---|
| `log_evidence` | forward estimate |
| `log_evidence_backward` | backward estimate |
| `log_evidence_se` | standard error of the forward estimate, from the spread across independent units (ladders, or ensembles of ladders) |
| `log_evidence_units` | the forward estimate of each unit |

With grouped runs (`n_groups > 1`) the first three keys hold one value per
group.

**Numerics.** The accumulation is in float64 and in the log domain, even when
the sampler runs in float32. Each sweep's terms are added with
`torch.logaddexp`, and the per-ladder sums are pooled with `torch.logsumexp`,
so no exponential is ever formed and large scores neither overflow nor
underflow. A state with zero target density (score −inf) contributes exactly
zero weight.

## Reading the estimate

* The forward estimate of Z is unbiased for independent draws, so its logarithm
  is biased low; the backward one is biased high. **Their gap** measures the
  discretization error of the ladder. It shrinks as temperatures are added (in
  the example above, from 0.35 at K = 8 to almost zero at K = 32).
  `nrptorch.sample` warns when the gap exceeds max(1, 3 × standard error).
* **The standard error** comes from the spread of the per-unit estimates. It
  is meaningful only if the run has mixed: a run that never visited a mode
  reports a confidently wrong log Z. Check the round-trip rate and R-hat first
  (see [Diagnostics](diagnostics.md)).
* **The value is relative to the reference's normalization.** With a prior
  reference, Z is the marginal likelihood of the data under that prior.

## Reference

* Syed, S., Bouchard-Côté, A., Deligiannidis, G. and Doucet, A. (2022).
  Non-reversible parallel tempering: a scalable highly parallel MCMC scheme.
  *Journal of the Royal Statistical Society Series B* 84(2), 321–350.
  [doi:10.1111/rssb.12464](https://doi.org/10.1111/rssb.12464)
