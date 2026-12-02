# XRR benchmark for nrptorch — design (approved by the user 3 Dec 2026)

Purpose: test NRPT on a real scientific posterior, X-ray reflectometry (XRR) of
K-slab organic films, using the layercount forward model, prior and NPE
(`llmlib/layercount`, DESIGN.md sections 2 and 19). There is no ground-truth
posterior, so correctness is judged only by (A) calibration over prior-drawn
curves and (B) missed solutions: whether the MCMC posterior contains the
solutions found by the trained NPE and the parameters that simulated the curve.

## 1. Problem

- Prior `distinct_npe` (layercount `params.PRIORS`): T ~ U[150, 450] A,
  d_min = 30 A, Dirichlet thickness split, SLD rho_k ~ U[6, 16] with adjacent
  contrast >= 2.0 (rejection), roughness sigma_j = u_j * min(20, 0.3 * min
  neighbouring d), background fixed at 1e-7, no misalignment (q_off = 0,
  r_s = 1), fixed grid q = 0.01-0.30 A^-1 (117 points), noise s ~ logU[0.1, 0.3].
- Parameters: the 3K+1 structural unit-cube coordinates u (T, K-1 sticks, K SLDs,
  K+1 roughnesses). D = 4 / 7 / 13 for K = 1 / 2 / 4.
- Forward model: layercount `fit_gpu.transform_t` + `model_t` (panpe `abeles`,
  Nevot-Croce, no smearing), float64 for the likelihood.
- Likelihood (layercount DESIGN section 2, s known per curve):

      log p(y | u) = -(1 / 2 s^2) * sum_i (ln y_i - ln R(q_i; u))^2 + const

- Sampling coordinates: z = logit(u) in R^D (the NPE's coordinates).
  Reference = the prior pushed to z: product of standard logistic densities,
  restricted to the contrast-feasible set (log_q = -inf where adjacent contrast
  < 2.0), sampled exactly by rejection. Its normalizing constant (log c_K) only
  matters for evidence, which is not computed here.
  Path: `GeometricPath(log_reference, sample_reference, log_likelihood=...)`.

## 2. Curves

- K = 4: the first N_cal = 300 curves of the existing i.i.d. test set
  `layercount/runs/npe_test/eval/test.npz` (seed 1919, unselected prior draws)
  for calibration; plus the 300 *selected* curves of `npe_test/ident/selection.json`
  (which already have NPE samples, brute-force fits and twin search) for the
  missed-solution check only (selected, so never used for calibration).
- K = 1, 2: 300 fresh i.i.d. curves each from the same prior at fixed K
  (seed 2026), generated with layercount's simulator. No NPE exists for these K.

## 3. Methods (equal target-evaluation budget per curve)

Per curve: 128 likelihood evaluations per sweep, 4096 warmup + 8192 production sweeps.
- NRPT: 32 temperatures x 4 independent ladders per curve, adaptive warmup (M2 defaults).
- RPT: same with per-ladder randomized parity.
- RWM: 128 untempered chains per curve, same adaptation.
- Ensemble (emcee stretch move, panpe `torchemcee` algorithm): 128 walkers per
  curve. torchemcee runs one ensemble per call, so the batch of curves uses a
  batched re-implementation (independent ensembles per curve), checked to be
  identical to torchemcee on one curve with fixed random numbers before use.
  4096 burn-in + 8192 production steps (128 evals each).
- NPE (K = 4 only): 20k flow samples per curve from `runs/npe_k4_11ea3df`
  (not an MCMC; a comparison point for calibration).

Draws kept for analysis: every 8th production sweep -> 1024 per chain
(4096 per curve for NRPT/RPT, 128 x 1024 for RWM/ensemble, subsampled to 4096).

### Library change needed: grouped slot parameters
Running 300 curves sequentially with 4 ladders each leaves the GPU idle
(~128 states per sweep; the throughput study shows sweep cost is flat to
~16k states). Proposal: densities may take a per-row group index
(`log_likelihood(x, group)`), and the sampler keeps slot parameters per group
(betas (G,K), step (G,K), preconditioner (G,K,D)), each group adapted from its
own ladders only. G = 1 is the current behaviour. With 300 curves x 4 ladders x
32 temperatures = 38,400 states per sweep, one run per K and method. Ladders of
different groups never interact; product-law tests are repeated per group.

## 4. (A) Calibration

For curve c (true u*_c ~ prior, y_c simulated) and coordinate j:

    PIT_{c,j} = (1/S) * sum_s 1[ z^{(s)}_{c,j} < z*_{c,j} ]

with S retained posterior draws. If the posterior is exact, PIT_{c,j} ~ U(0,1)
across curves (simulation-based calibration).
- Statistic: KS distance of {PIT_{c,j}}_c from U(0,1) per coordinate j, with
  its p-value; also central 50 % and 90 % interval coverage, each with a
  binomial standard error over 300 curves.
- Control: the same statistic for the NPE (K = 4) on the same curves.
- Multiple testing: report all coordinates; flag Bonferroni p < 0.05 / D.
- Limits: KS at N = 300 detects deviations of ~0.08 in CDF. A sampler that
  returns the prior passes calibration, so posterior contraction
  (posterior sd / prior sd, median over curves) is reported next to it.
  Calibration is a population check; it does not show that any single posterior
  is right.

## 5. (B) Missed solutions

Distance between two parameter sets: layercount's profile distance, the mean
|delta rho(z)| between the two SLD depth profiles on the 1 A grid (units 1e-6 A^-2).

Candidate solutions for curve c:
- u*_c, the simulating parameters;
- NPE samples (K = 4) whose chi^2 is within chi^2_{0.95, D} of the best chi^2
  found for the curve by any method (NPE, brute force, or MCMC);
- brute-force multistart fits (selected curves) within the same chi^2 level.

A candidate a is covered by a method if
min over the method's retained draws of dist(a, draw) <= tau.

tau is calibrated from self-coverage, not chosen by hand: split each method's
draws for a curve into halves; tau = 99th percentile over curves of the
distance from a draw of one half to its nearest draw in the other half (NRPT
on K = 1, where posteriors are unimodal). Before use, I will show how all four
methods score on that calibration set.

Reported per method and K:
- fraction of curves where u*_c is not covered;
- fraction of curves with at least one uncovered NPE / brute-force candidate,
  and the number of uncovered candidate clusters;
- the reverse: MCMC draws within the chi^2 level that the NPE does not cover;
- best chi^2 reached by each method relative to the best known for the curve
  (a miss of a better optimum is a definite failure of that sampler).

## 6. Diagnostics reported alongside

R-hat and bulk ESS over each curve's chains, NRPT round-trip rate and barrier
estimate per curve, wall time (CUDA-synced), evaluations, nonfinite counts.

## 7. Order and cost

1. Grouped slot parameters + tests + codex review.
2. XRR target module (logit prior, rejection reference, likelihood) + batched
   ensemble baseline (checked against torchemcee) + codex review.
3. K = 1, 2 (calibration + u* coverage); then K = 4 (all checks).
Cost estimate is pending a measurement of Abeles throughput at 38k states;
the runs are local on the RTX 3060.

## 8. Companion: Gaussian mixtures with known posterior (added 3 Dec 2026 at the user's request)

Synthetic multimodal targets with exact truth, run before the XRR study
(benchmarks/targets.py `gmm`, suite `gmm` in benchmarks/run.py).
- (D, M) in {(2, 4), (8, 4), (16, 8), (32, 4)}; minimum pairwise separation 6 or 10,
  measured as min(Mahalanobis distance under Sigma_a, under Sigma_b).
- Component m: covariance s_m Q_m diag(lambda_m) Q_m^T, Q_m Haar-random,
  lambda ~ logU[0.25, 4] (condition number up to 16), s_m ~ logU[0.5, 2]
  (width disparity up to 4x between modes); weights Dirichlet(1) floored at 0.05.
- Reference N(0, r^2 I) with r = (max |mu| + 3 max sd) / 2.
- Exact truth: mixture mean and covariance in closed form; component weights
  through responsibilities, E_p[r_m(X)] = w_m (exact even under overlap).
- Metrics: gmm_tv = 0.5 * sum_m |w_hat_m - w_m| with w_hat_m = mean of r_m over
  retained draws (and its between-chain SE); gmm_missed = #components with
  w_hat_m < w_m / 10; gmm_frac_chains_all = fraction of chains with at least one
  draw of responsibility > 0.5 in every component; cov_err = max_ij |C_hat - C| /
  (sd_i sd_j); plus mean_err, ESS, R-hat as in the main suite.
- Methods NRPT / RPT / RWM, K = 128 temperatures x B = 16 ladders vs 2048 RWM
  chains (equal evaluations per sweep), 4096 + 8192 sweeps, 3 seeds, overdispersed
  and missed-mode (all chains start in the largest component) initialization.
- Truth checked: 200k exact draws reproduce weights to 0.002 and the covariance
  to 0.007 (correlation scale); log density matches torch.distributions to 1e-12.
