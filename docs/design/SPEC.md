# GPU-native nonreversible parallel tempering

**Implementation specification — v0.1 (2026-12-02)**

Status: proposed design; not yet implemented or benchmarked. Target: standalone PyTorch library, with possible downstream integration into sbi/Pyro and an independent BlackJAX contribution if useful.

## 1. Goals and scope

Build a correct, accelerator-native, extensible nonreversible parallel tempering (NRPT) sampler for continuous unnormalized densities, emphasizing expensive batched scientific likelihoods and neural density estimators. Optimize effective posterior samples per second, not swap acceptance alone.

- MVP: geometric annealing, exact reference refresh, batched random-walk Metropolis, deterministic even–odd exchanges, diagnostics, fixed schedules and reproducible tests.
- Next: MALA, fixed-length HMC, adaptive schedules and preconditioning, compilation, evidence estimation, population proposals.
- Research extensions: learned references, nonlinear paths, transport exchanges, hardware-aware resource allocation and exchange networks.
- Non-goals for MVP: distributed execution, NUTS, discrete or transdimensional models, automatic inference from probabilistic programs, production-quality neural transport training.

Use PyTorch first for control over batching and integration with existing models. Keep interfaces backend-neutral in spirit, but do not build a backend abstraction before the algorithm is validated. Pigeons.jl is an algorithmic reference, not a dependency. Existing JAX implementations and BlackJAX are comparison/integration candidates; their current API and performance must be audited before claiming a gap.

## 2. Mathematical contract

Let `log_q(x)` denote a normalized, sampleable reference density and `log_p(x)` an unnormalized target density. They must be expressed in the same coordinate system and relative to the same base measure. Define

$$s(x)=\log p(x)-\log q(x),\qquad \ell_\beta(x)=\log q(x)+\beta s(x).$$

Use a strictly increasing ladder $0=\beta_0<\cdots<\beta_{K-1}=1$, with $K\ge2$. The joint invariant density for a ladder is

$$\Pi(x_0,\ldots,x_{K-1})=\prod_{i=0}^{K-1}\pi_{\beta_i}(x_i),\quad \pi_\beta(x)\propto\exp\ell_\beta(x).$$

For Bayesian inference, use the prior as reference and supply `log_likelihood` directly as the score to avoid cancellation. For the generic path, the reference must cover target support (up to null sets); every intermediate distribution must be proper and the exploration/exchange process must permit access to relevant modes. Prefer a reference with common support and suitable tails. In the initial implementation require finite reference log density wherever the target is positive. Handle target-zero states at the reference endpoint explicitly; never rely on `0 * (-inf)`.

One **sweep** = one local exploration block followed by one exchange parity. One **cycle** = two consecutive sweeps. Parity alternates deterministically, including across chunk boundaries, checkpoint/resume and warmup. Each constituent kernel preserves the joint distribution; the alternating process is time-inhomogeneous on positions alone, and can be represented on positions plus a parity bit. The two-sweep composition is generally nonreversible. Ergodicity and mixing are separate from invariance. Do not equate deterministic parity with a guarantee of fast mixing.

## 3. Tensor layout and state ownership

Use `B` independent ladders, `K` temperatures, `D` unconstrained coordinates. Public sample layout is `(S, B, D)` for `S` retained target draws.

| Field | Shape | Ownership |
|---|---|---|
| `x` | `(B,K,D)` | Traveling state |
| `log_q`, `log_p` or `score` | `(B,K)` | Traveling cache |
| `grad_q`, `grad_p` or `grad_score` (optional) | `(B,K,D)` | Traveling cache |
| `replica_id` | `(B,K)` int64 | Traveling label, unique within ladder |
| `betas` | `(K,)` | Fixed temperature slots |
| `step_size` | `(K,)` | Slot parameters |
| `precond_diag` | `(K,D)` | Slot parameters |
| `parity`, `sweep_index` | scalar | Sampler state |

Use a shared schedule across ladders initially. Independent ladders must not interact in MVP or when used for conventional independent-chain diagnostics. A future walker axis `(B,K,W,D)` will allow independent populations per ladder. Flatten leading dimensions to `(B*K,D)` for model calls if needed. No loops over B or K in the hot path.

Device/dtype explicit; initial default float32 states and model evaluation, float64 optional for reference tests and reductions where supported. No automatic mixed precision in acceptance calculations. Document that numerical precision is hardware/model dependent. Targets must be batch-separable (no batch-normalization in training mode, batch-coupled reductions or stochastic density evaluations). Reject accidental shape broadcasting.

## 4. Public API (proposed)

```python
import torch
from nrpt import NRPT, GeometricPath, RandomWalkMH

path = GeometricPath(
    log_reference=prior.log_prob,  # wrapper returns one scalar per state
    sample_reference=sample_prior, # accepts shape, generator, device, dtype
    log_likelihood=log_likelihood,
)
sampler = NRPT(
    path=path,
    explorer=RandomWalkMH(step_size=0.1),
    n_temperatures=64,
    n_ladders=8,
    device='cuda', dtype=torch.float32, seed=42,
)
state = sampler.initialize()  # prior samples or explicit x0
state, warmup_info = sampler.warmup(state, n_sweeps=2048,
                                    adapt_schedule=False)
result = sampler.sample(state, n_sweeps=8192, thin=1)
# result.samples: (8192, 8, D)
# result.state: resumable final state
# result.diagnostics: exchange/local acceptance, round trips, etc.
```

The numbers are examples, not defaults justified by benchmarks. Support a generic `log_target` alternative to `log_likelihood`, but reject passing both. `sample_reference` must give exact independent draws; adapt PyTorch Distribution objects through a wrapper (not every distribution accepts a generator). Users with constrained parameters provide an unconstraining bijection including its log-Jacobian for both densities, or use explicit bounded-support RWM with rejection. Default to unconstrained coordinates for gradient kernels. Output transformation is optional and applied after sampling.

### Interfaces

- `AnnealingPath`: reference sampling; evaluate component caches; evaluate tempered density/gradient; optionally cross-evaluate arbitrary temperatures. `GeometricPath` is optimized for cached exchange.
- `Explorer`: pure local transition given state, slot parameters, and randomness; returns updated state and local statistics.
- `Communicator`: parity-aware joint transition; initially `EvenOddExchange`, later transport proposals.
- `Adaptation`: warmup-only schedule and local tuning, separate from sampling.
- `NRPT`: initialization, orchestration, diagnostics, checkpointing and result collection.

Use immutable or explicitly owned state containers (dataclass/NamedTuple of tensors); avoid mutable aliases in transition logic. Keep public orchestration separate from compile-friendly tensor kernels. Checkpoints include caches, labels, parity, counters, configuration and RNG state; do not promise bitwise reproducibility across devices or PyTorch versions.

## 5. Core transitions

### 5.1 Local exploration

For each sweep, refresh beta=0 exactly from the reference; evaluate and cache its components for future exchanges. Apply `L` local steps to other slots (default L=1). The reference label remains at its slot when its state is refreshed; labels track communication histories, not immutable particle values. Refresh once per sweep unless configured otherwise. Avoid wasteful target evaluation at beta=0 except where needed for the score cache.

For symmetric Gaussian RWM, propose $y=x+\epsilon_i M_i^{1/2}z$, $z\sim N(0,I)$. Accept with `log(u) < min(0, ell_beta(y)-ell_beta(x))`. Update all traveling caches using the same acceptance mask. If a valid current state has a proposed log density of negative infinity, reject; NaN or positive infinity should be counted and surfaced, with configurable fail-fast behavior. Initialization must yield a finite tempered density at each slot; use explicit initial states or a bounded retry strategy, not an infinite loop.

### 5.2 Deterministic even–odd exchange (DEO)

For parity 0, pair (0,1), (2,3), ...; for parity 1, pair (1,2), (3,4), ... . Unmatched endpoints stay unchanged. For each disjoint pair i,j=i+1:

$$a_{ij}=(\beta_j-\beta_i)(s(x_i)-s(x_j)),\qquad \alpha_{ij}=\exp(\min(0,a_{ij})).$$

Sample independent uniforms over pairs and ladders. Swap exactly when `log(u) < min(0,a)`. No additional density or gradient evaluations for geometric paths. Swap positions, all caches, and labels together; do not swap step sizes, preconditioners or slot statistics. With a target-zero reference draw, a swap into positive beta is rejected. For ambiguous nonfinite arithmetic, use explicit endpoint/general-density logic or fail fast; never silently accept NaNs.

```python
# Conceptual kernel; gather both sides before scattering to avoid aliasing.
i, j = pair_indices[parity]
log_a = (beta[j] - beta[i]) * (score[:, i] - score[:, j])
accept = torch.log(u) < torch.minimum(log_a, torch.zeros_like(log_a))
# Construct per-ladder permutation (or paired where/scatter).
# Apply identical permutation to every traveling field.
parity = 1 - parity
```

Evaluate two implementations: pairwise gather/where/scatter and a full slot permutation followed by gather. Precompute pair indices on device. No sorting. Test odd and even K, including K=2 (one parity has no pairs). Provide reversible baseline using independently randomized parity each sweep with the same exploration, rather than confounding comparisons with different local kernels.

### 5.3 MALA (phase 2)

For fixed positive diagonal or SPD slot matrix M,

$$y=x+\tfrac12\epsilon_i^2 M_i\nabla\ell_i(x)+\epsilon_i M_i^{1/2}z.$$

Accept using the full asymmetric Hastings ratio, including forward and reverse Gaussian proposal densities. Cache component gradients so the tempered gradient can be reconstructed after swaps. Compute batched gradients via `autograd.grad(log_density.sum(), x)` only if outputs are batch-separable; use separate component VJPs or a verified equivalent. Detach states between transitions; no graph across sweeps. Do not omit the reverse proposal correction. Benchmark the cost of caching both gradients versus recomputing tempered gradients, particularly for expensive models.

### 5.4 Fixed-length HMC (phase 2)

Use momentum covariance H (mass matrix), kinetic energy $p^TH^{-1}p/2$, reversible leapfrog integrator and Hamiltonian MH correction. Note that HMC mass convention is inverse to the MALA proposal covariance convention when matching geometry. Refresh momentum for each trajectory, so no persistent momentum is exchanged. Fixed trajectory length across a batch initially; randomized shared lengths are acceptable if chosen independently of state. Include divergence and nonfinite-energy diagnostics. Add NUTS only if a compelling batching strategy emerges.

### 5.5 Differential evolution (phase 3)

Introduce W walkers per independent population rather than coupling B diagnostic ladders by default. Update one subset while the complementary subset is frozen; sample ordered donor pairs at the same temperature, symmetric difference scaling and symmetric jitter. For $y=x+\gamma(x_a-x_b)+\eta$, use symmetric MH correction when proposal symmetry holds. Alternate frozen groups; require enough donors. Exchanges operate along each walker ladder, preserving the product law. Validate dependence and compute diagnostics across independent populations, not interacting walkers treated as independent chains.

## 6. Adaptation and communication theory

Let r_i denote stationary mean rejection on edge i. For geometric paths the local barrier is

$$\lambda(\beta)=\tfrac12 E_{X,Y\sim\pi_\beta}|s(X)-s(Y)|,\qquad \Lambda=\int_0^1\lambda(\beta)d\beta.$$

For small intervals, $r_i\approx\lambda(\beta_i)\Delta\beta_i$. Under idealized efficient local exploration, the aggregate NRPT round-trip rate per sweep in the standard convention is

$$\tau=\left[2+2\sum_i r_i/(1-r_i)\right]^{-1},$$

approaching $1/[2(1+\Lambda)]$ as ladder resolution increases. This is not a general empirical guarantee; correlated local exploration can invalidate the index-process approximation. Report observed rates and precisely define the counting convention.

### 6.1 Schedule adaptation

1. Start with uniform beta or user-specified strictly increasing grid.
2. In each warmup round accumulate expected rejection `1-alpha` for attempted edges, summed across ladders and sweeps, with attempt counts. Compute stably via `-expm1(min(0, log_a))`.
3. Form a piecewise-linear cumulative barrier with increments estimated r_i (small-gap approximation). Optionally add a small positive floor for strict invertibility; handle zero total barrier by retaining uniform or existing schedule. Very high rejection signals inadequate resolution or poor exploration, not merely a numerical issue.
4. Invert cumulative barrier at equally spaced quantiles. Enforce endpoints, minimum spacing, monotonicity and optionally damp grid changes. If strict spacing cannot be met, raise a configuration error.
5. Reassign slot betas without changing x; re-evaluate derived tempered quantities from component caches. Re-equilibrate before estimating new statistics. Do not treat earlier warmup draws as posterior samples.
6. Increase round lengths geometrically (example 128, 256, 512, ... sweeps), respecting warmup budget and minimum attempts per edge. Freeze all parameters for production and reset production diagnostics.

Initial K is fixed during warmup; dynamic ladder resizing is later work. Monitor local exploration quality, acceptance and mode diversity alongside barrier estimates. A rough `K-1 ~ 2*Lambda` heuristic is only a starting point for CPU-like resource assumptions, not a GPU optimum.

### 6.2 Local tuning

Use per-temperature acceptance targets as configurable heuristics (RWM ~0.234, MALA ~0.574, HMC ~0.8; first two derived under restrictive asymptotic conditions). Tune log step sizes with diminishing Robbins–Monro updates or dual averaging during warmup. Keep parameters bounded. Estimate diagonal variance with regularization and optional smoothing across neighboring temperatures; freeze before production. Global multimodal covariance can badly overestimate local scales; consider robust scales and mixtures of fixed kernels later. Re-tune following large grid shifts. Do not use state-dependent preconditioners without appropriate proposal corrections.

## 7. GPU engineering

- Keep all states, RNG draws, counters, and adaptation accumulators on device during sweeps. No `.item()`, `.cpu()`, synchronization or host-driven branches on tensor data in hot loops.
- Batch target evaluations; avoid Python loops over temperatures and walkers. Reference refresh and local updates can use separate fixed-shape batches; benchmark against full-batch masked computation.
- Use eager PyTorch as correctness reference, then `torch.compile` on fixed-shape kernels or sweep blocks; test graph breaks, compilation cost, recompilation, and memory use. Compile two parity-specialized sweeps into a cycle if useful. Handle odd chunk lengths correctly.
- CUDA graphs optional after validating static shapes, RNG and autograd compatibility. Do not require them for MVP.
- Explicit randomness strategy: separate streams or seeded generator policy for initialization, local proposals and exchanges; test deterministic replay in supported configurations. Prefer passing random tensors to pure kernels for unit tests. Do not assume arbitrary PyTorch sampling APIs honor a generator.
- Preallocate output buffers or chunk production samples. Store cold samples by default; optional selected-temperature snapshots. No automatic thinning except storage constraints. Stream diagnostics with bounded memory. Account for sample copies before mutable buffers are reused.
- Benchmark FP32/FP64 against numerical reference; consider high-precision acceptance differences/reductions independently of model dtype. Avoid storing unnecessary full gradients.
- Measure CUDA runtime using synchronized boundaries or CUDA events, not unsynchronized Python timers. Separate compilation, warmup, steady-state and end-to-end times.
- Multi-GPU later: first distribute independent ladders; only then consider splitting a ladder across devices and exchanging boundary states/caches. Benchmark communication overhead and load balancing.

## 8. Population allocation and hardware-aware tuning

Three distinct axes: K improves annealing resolution and communication, B supplies independent populations and parallel cold draws, W supplies within-temperature population proposals. Under a fixed memory/time budget, compare ESS/sec across K and B first, then W. No assumption that extra replicas are free; measure throughput as a function of batch size and target cost.

Use a grid such as K in {8,16,32,64,128,256}, B in {1,4,8,16,32}, subject to memory. Compare equal wall-clock budgets including warmup, and equal target-evaluation budgets. Optimize both continuous ESS and mode-specific accuracy. Pilot runs may select allocation, but freeze topology during production. Variable local exploration effort L_i is a research extension: masked execution may waste GPU work; group temperatures or use separate batches only if profiling supports it. Any schedule of local kernel applications must preserve stationarity (fixed or independently randomized selection).

## 9. Diagnostics and evidence

Track per edge attempts, binary accepts, mean acceptance probabilities, and per slot local acceptance. Track replica IDs and endpoint visits with a per-label state machine: a round trip starts on a reference visit, reaches target, then returns to reference; count completed trips only, not initial partial paths. Report aggregate trips per sweep per ladder and individual passage times; document burn-in/reset and endpoint semantics. Track cold-chain ESS and rank-normalized split R-hat across independent ladders (at least four recommended), plus mode indicator ESS where labels are available. Frequent round trips do not certify mode mixing. Do not treat intermediate samples as posterior draws.

For a normalized reference, thermodynamic integration estimates

$$\log Z_p=\int_0^1 E_{\pi_\beta}s(X)\,d\beta.$$

Use trapezoidal integration initially, and stepping-stone estimates via `logmeanexp(Delta_beta * score)` at lower endpoints. Use stationary production samples only, track both MC and discretization error, and validate on analytic evidence. Account for cross-temperature and temporal correlations using independent ladders or block resampling of entire sweeps. An unnormalized reference gives only log normalizer ratio. Finite score moments and valid path endpoints are required for ordinary TI; report failure for nonintegrable endpoint behavior. Schedule optimal for communication need not be optimal for evidence.

## 10. Correctness test plan

| Test | Acceptance criterion |
|---|---|
| Pair construction | All valid edges visited once per cycle; disjoint within each sweep; correct K=2, odd/even K |
| Exchange algebra | Cached geometric ratio matches full joint density difference for finite random examples |
| Forced swaps/rejections | Identical permutation of all traveling fields; slot parameters unchanged |
| Reference endpoint | Exact refresh; no NaN at beta=0 with target-zero states; invalid swaps rejected |
| Product invariance | Start from independent exact tempered Gaussian draws; one sweep/cycle preserves all marginal and cross-slot moments within MC error |
| Gaussian posterior | Cold mean/covariance and quantiles match analytic values with uncertainty-aware tolerances |
| MALA/HMC | Compare Hastings ratios to scalar reference; HMC reversibility/energy checks; analytic moments |
| Adaptation | Strictly increasing grid, endpoints fixed, finite parameters, warmup excluded, production frozen |
| Labels/round trips | Hand-constructed exchange sequences give expected counts and no partial trips |
| Checkpoint | Resumed run matches uninterrupted run with fixed randomness under supported configuration |
| Batch/device parity | CPU/GPU and eager/compiled compare under supplied random tensors, within dtype tolerances |
| Evidence | Known Gaussian log normalizer ratio recovered within MC and quadrature error |
| Failure paths | Shape errors, invalid initialization, nonfinite gradients, RNG/config errors surfaced |

Use deterministic algebraic tests in CI; statistical tests use seeded replicates and uncertainty-calibrated tolerances rather than flaky fixed thresholds. CPU CI mandatory; optional GPU CI. Compare against a simple scalar implementation independently written from the vectorized kernel. Invariance tests are not sufficient to establish convergence on hard targets.

## 11. Benchmark suite and reporting

Targets: isotropic and correlated Gaussians (dimension sweep), separated Gaussian mixtures, unequal mode weights, narrow/wide mixture components (entropic bottleneck), Neal funnel, double well, and eventually expensive scientific forward models and BNNs. Ising model only after discrete-state extension. Include ground-truth samples, moments, weights or reliable numerical reference wherever possible. Test deliberately missed-mode initialization as well as overdispersed initialization.

Baselines: same implementation with randomized parity (RPT), batched RWM/MALA/HMC without tempering, Pigeons.jl, existing JAX NRPT, and later NUTS/tempered SMC/DE-MCMC. Match target parameterization and precision; record hardware, versions, tuning budgets, number of evaluations and device transfer costs. Cross-language CPU/GPU comparisons must be labeled as system comparisons, not pure algorithmic comparisons.

Report ESS/sec, ESS/evaluation, mode-indicator ESS, mode weight error, mode discovery time, observed round trips, barrier estimate, R-hat, peak memory, throughput, compilation/warmup time and failure rates across seeds. Distinguish gradient from density evaluations. Report no-mode-transition runs rather than silently dropping them. Use uncertainty intervals and multiple seeds; no claims of superiority before measurement.

## 12. Research extensions (not MVP requirements)

### Learned references

Train normalized sampleable q_phi with exact log density (e.g. normalizing flow) using forward KL on approximately equilibrated posterior samples. Adapt only during warmup, then freeze; invalidate and refresh all reference caches after parameter changes. Compare against prior reference, defensive mixture `(1-eps)*q_phi + eps*q0` and separate prior/learned paths. A defensive mixture protects support only when its base does; it does not ensure discovery of missed modes. Avoid training solely on a collapsed chain and interpreting high acceptance as correctness.

### Optimized nonlinear paths

Generalize path to unnormalized `f_phi(x,beta)` with correct endpoints and proper intermediate distributions. Exchange uses four cross-density terms rather than cached geometric formula. Optimize the generalized barrier `0.5 * integral E|partial_beta f(X,beta)-partial_beta f(Y,beta)| d beta`, accounting for sampling quality and training cost. Investigate arithmetic mixtures and neural paths before complex objectives. Freeze learned path for production.

### Transport-assisted exchange

For invertible T from i to j, propose `(x_i,x_j) -> (T^{-1}(x_j), T(x_i))`. The involutive deterministic proposal has MH log ratio equal to the joint density difference plus `log|det DT(x_i)| + log|det DT^{-1}(x_j)|`. Validate identity-map reduction, inverse consistency and Jacobians. Stochastic transports/diffusions require a valid extended-space or forward/reverse proposal correction; approximate diffusion sampling alone is not exact. Benchmark cost against ordinary swaps and reference-only learning. Consult Generalised Parallel Tempering before fixing the interface.

### Exchange graphs

Explore multiple paths from different references and graph matchings. A fixed sequence of disjoint valid MH exchanges preserves the product law; that alone does not establish a nonreversible round-trip advantage on a general graph. Define distinct slots, target multiplicities, routing and label diagnostics explicitly. State-dependent edge selection requires correction unless invariance is proved.

## 13. Repository and milestones

```text
nrpt/
  pyproject.toml
  README.md
  src/nrpt/
    __init__.py
    state.py
    paths.py
    sampler.py
    exchange.py
    explorers/{rwm,mala,hmc}.py
    adaptation.py
    diagnostics.py
    evidence.py
  tests/
    test_exchange.py
    test_invariance.py
    test_state.py
    test_sampling.py
    test_adaptation.py
    test_evidence.py
  benchmarks/
    targets.py
    run.py
    configs/
  examples/
    gaussian_mixture.py
```

Implement only modules needed at each milestone. Use type hints, pytest, documented shape contracts, and a minimal dependency set (PyTorch; optional diagnostic/plotting packages). Choose a license before publishing (MIT or Apache-2.0 candidates; not decided here).

| Milestone | Deliverable / exit gate |
|---|---|
| M0 | Scalar reference + vectorized exchange; algebra, label and invariance tests pass |
| M1 | End-to-end fixed-grid RWM NRPT on CPU/GPU, exact reference refresh, checkpointing; analytic Gaussian and mixture validation |
| M2 | Schedule adaptation, local tuning, diagnostics; production parameters frozen and adaptation tests pass |
| M3 | MALA/HMC, compiled sweeps, profiling and reproducible baseline benchmarks |
| M4 | Evidence, population DE, allocation study; accuracy and dependence diagnostics |
| M5 | Learned references/paths and transport exchange experiments; evaluate methodological novelty separately |

First implementation should stop at M1 until correctness is established. Do not prematurely optimize or make neural extensions prerequisites. Framework integration decisions follow API stabilization and comparative benchmarks.

## 14. Literature and implementation references

Starting points from the design discussion; verify current repositories, versions and bibliographic metadata before publication. No source-code audit or benchmark has yet been performed.

- Syed et al., *Non-reversible parallel tempering: a scalable highly parallel MCMC scheme*, [arXiv:1905.02939](https://arxiv.org/abs/1905.02939).
- Syed et al., *Parallel Tempering on Optimized Paths*, [ICML 2021](https://proceedings.mlr.press/v139/syed21a.html).
- *Parallel Tempering With a Variational Reference* (2022), search by title for definitive bibliographic record.
- *Uniform Ergodicity of Parallel Tempering* (2024), search by title for definitive bibliographic record.
- *Generalised Parallel Tempering: Flexible Replica Exchange via Flows and Diffusions* (2025), search by title for definitive bibliographic record.
- [Pigeons.jl](https://pigeons.run/), reference for adaptive and distributed PT.
- [BlackJAX repository](https://github.com/blackjax-devs/blackjax), potential upstream target.
- [Estep-Bingham-Lab/nrpt](https://github.com/Estep-Bingham-Lab/nrpt), candidate JAX baseline; verify capabilities and status.

## 15. Open decisions

- Final package name, license, supported PyTorch/Python versions and hardware targets.
- Exact reference sampling API and constrained-coordinate adapter.
- Whether dual component gradients are worthwhile on expensive targets.
- Best K/B/W allocation, local step count, swap implementation and compilation granularity.
- Whether to integrate into sbi/Pyro or contribute a JAX port after benchmarks.
- Whether learned references, transport or hardware-aware allocation provide sufficient novelty for a methods paper.

These are deliberately left open; example settings are provisional. The main design commitment is a correct fixed-path sampler with extensible local and communication kernels, not a particular performance claim.
