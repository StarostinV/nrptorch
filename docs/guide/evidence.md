# Log-evidence

Every production run also estimates the normalizing constant of the target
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

## Four estimators from one run

NRPT already caches the score `s(x)` of every replica at every temperature. All
four estimators read these scores, so none of them costs an extra density
evaluation. They are all computed from the same sweeps of `NRPT.sample`, every
sweep, regardless of `thin`. With `h_i = β_{i+1} − β_i`:

| Estimator | Identity | Notes |
|---|---|---|
| stepping stone (`log_z_ss`) | `log Z = Σ_i log E_{π_{β_i}}[exp(h_i s)]` | exact for any ladder; valid when the target is zero where the reference is not |
| reverse stepping stone (`log_z_ss_reverse`) | `−log Z = Σ_i log E_{π_{β_{i+1}}}[exp(−h_i s)]` | requires that the target is positive wherever the reference is; reported as NaN otherwise |
| thermodynamic integration (`log_z_ti`) | `log Z = ∫_0^1 E_{π_β}[s] dβ`, trapezoid rule over the ladder | quadrature error on coarse ladders; −∞ when the reference has mass where the target is zero |
| corrected TI (`log_z_ti_corrected`) | trapezoid minus `h_i² (Var_{i+1}[s] − Var_i[s]) / 12` | uses `dE_β[s]/dβ = Var_β(s)` (Friel, Hurn and Wyse, 2014) |

`result.evidence` (`nrptorch.evidence.EvidenceResult`) contains:
* each estimate with its Monte Carlo standard error (`mcse_*`);
* `log_z` and `mcse`, the primary estimate (stepping stone);
* `log_z_units`, the per-unit estimates of every method;
* the temperature-wise `betas`, `score_mean` and `score_var`;
* `support_mismatch`, true when reference draws with zero target density were
  seen;
* `n_nonfinite_scores`.

With grouped runs (`n_groups > 1`), the estimates are tensors of shape `(G,)`,
one per target.

**Uncertainty.** The independent units are the ladders, or the ensembles of
ladders with an ensemble explorer. `mcse_*` is the leave-one-unit-out jackknife
of the pooled estimate. This accounts for autocorrelation and for the
dependence between temperatures, because each unit contributes whole-run
statistics. It does not capture a bias shared by all units, such as a mode that
no ladder has found.

**Numerics.** All statistics are float64, even when the sampler runs in
float32:
* The stepping-stone terms are accumulated with `torch.logaddexp` and pooled
  with `torch.logsumexp`, so no exponential is ever formed, and large scores
  neither overflow nor underflow.
* Score moments use Welford's algorithm.
* Scores of −∞ (zero target density) are counted separately.
* NaN scores make every estimate NaN.

**Long runs in several calls.** `result.evidence_stats` holds the underlying
statistics, including the run's layout (groups and ensembles).
`a.evidence_stats.merge(b.evidence_stats).result()` gives exactly
the estimates of one call over the same sweeps. `to_dict()` / `from_dict()`
save the statistics with a checkpoint.

## Reading the estimates

* **Forward against reverse stepping stone.** For independent draws, the
  forward estimate of Z is unbiased, so its logarithm is biased low; the
  reverse one is biased high. A gap between them larger than their MCSE
  points to poor overlap between neighbouring temperatures or too few sweeps.
  It is a sampling diagnostic, not a discretization error, since both
  identities are exact for any ladder. `nrptorch.sample` warns when the gap
  exceeds max(1, 3 × MCSE).
* **TI against stepping stone.** In the example above, plain TI is off by 2.4
  nats at K = 8, and corrected TI by 1.2. At K = 32 both TI estimates are close,
  while stepping stone is accurate at both ladder sizes. A disagreement between
  TI and stepping stone indicates quadrature error, which more temperatures
  reduce.
* **Mixing comes first.** A run that never visited a mode reports a
  confidently wrong log Z under every estimator. Check the round-trip rate and
  R-hat (see [Diagnostics](diagnostics.md)) before trusting any of them.

## References

* Syed, S., Bouchard-Côté, A., Deligiannidis, G. and Doucet, A. (2022).
  Non-reversible parallel tempering: a scalable highly parallel MCMC scheme.
  *Journal of the Royal Statistical Society Series B* 84(2), 321–350.
* Friel, N., Hurn, M. and Wyse, J. (2014). Improving power posterior
  estimation of statistical evidence. *Statistics and Computing* 24, 709–723.
* Xie, W., Lewis, P. O., Fan, Y., Kuo, L. and Chen, M.-H. (2011). Improving
  marginal likelihood estimation for Bayesian phylogenetic model selection.
  *Systematic Biology* 60, 150–160. (Stepping-stone sampling.)
