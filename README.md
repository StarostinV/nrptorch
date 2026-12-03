# nrptorch

GPU-native **nonreversible parallel tempering** (NRPT) in PyTorch for continuous,
unnormalized densities: many independent tempering ladders, all temperatures and
all local moves batched on the device, deterministic even/odd swaps, exact
reference refreshes, adaptive temperature schedules, and diagnostics that say when
a run should not be trusted.

![Nonreversible vs reversible parallel tempering on a 2-D Gaussian mixture](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/nrpt_gmm2d.gif)

*Nonreversible and reversible parallel tempering differ only in the swap schedule
(alternating even/odd pairs vs a random parity each sweep): same 32 temperatures,
same tuning (a separate pilot run), same local moves, same budget. The animation shows
the whole run: at sweep 0 every chain sits in one mode of a four-mode mixture. Bars:
estimated weights (outlines: true weights). Right: error of the weights over sweeps;
"no tempering" is 256 random-walk chains with the same density evaluations. Over 4
seeds the error after 1,200 sweeps is 0.09 [0.057, 0.108] for NRPT and 0.34
[0.31, 0.38] for reversible PT (script:
[`docs/figures/make_animation.py`](https://github.com/StarostinV/nrptorch/blob/main/docs/figures/make_animation.py)).*

Design: [`docs/SPEC.md`](https://github.com/StarostinV/nrptorch/blob/main/docs/SPEC.md), [`docs/EXPLORERS_DESIGN.md`](https://github.com/StarostinV/nrptorch/blob/main/docs/EXPLORERS_DESIGN.md).
License: MIT.

## How it works

A ladder holds K replicas at inverse temperatures `0 = beta_0 < ... < beta_{K-1} = 1`
of the geometric path

    log pi_beta(x) = log q(x) + beta * s(x),     s = log p - log q

between a normalized, exactly sampleable reference `q` (for Bayesian problems, the
prior; then `s` is the log-likelihood) and the target `p`. One **sweep** is

1. an exact fresh draw from `q` at `beta = 0`,
2. local moves (random-walk Metropolis, any `pi_beta`-invariant kernel) at every
   other temperature,
3. one round of swaps between neighbouring temperatures: pairs (0,1),(2,3),...
   on even sweeps and (1,2),(3,4),... on odd sweeps. A swap of `i` and `i+1` is
   accepted with probability `min(1, exp((beta_{i+1} - beta_i)(s(x_i) - s(x_{i+1}))))`,
   computed from cached values: no extra density evaluations.

Every kernel leaves the product of the tempered distributions invariant; the
alternating (deterministic) swap parity makes replicas travel between reference and
target in persistent sweeps, so a round trip takes O(K) sweeps instead of the O(K^2)
of randomly chosen swap pairs (Syed et al., 2019). The local kernel is pluggable:
NRPT decides how states move between temperatures; the explorer decides how they
move at one temperature.

## Installation

```
pip install nrptorch
```

Requires Python >= 3.10 and PyTorch >= 2.1 (install the CUDA build of PyTorch first
for GPU runs). From source: `pip install -e ".[dev]"`.

## Usage

```python
import torch
from nrptorch import NRPT, GeometricPath, RandomWalkMH, DiagNormalReference

prior = DiagNormalReference(torch.zeros(D), torch.ones(D))       # exact, generator-aware sampling
path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood)
sampler = NRPT(path, RandomWalkMH(step_size=0.3), n_temperatures=32, n_ladders=16,
               device="cuda", dtype=torch.float32, seed=0)
state = sampler.initialize()
state, info = sampler.warmup(state, n_sweeps=4096, adapt_schedule=True, adapt_local=True)
result = sampler.sample(state, n_sweeps=8192, thin=4)
result.samples        # (S, B, D): cold-temperature draws of B independent ladders
result.diagnostics    # swap rejection per edge, barrier estimate, round-trip rate, ...

from nrptorch import diagnostics as dg
dg.rhat(result.samples[..., 0].cpu())      # rank-normalized split R-hat across ladders
dg.ess_bulk(result.samples[..., 0].cpu())  # bulk ESS (matches arviz-stats)
torch.save(sampler.checkpoint(result.state), "ckpt.pt")   # exact resume, incl. RNG state
```

**Warmup adaptation** (frozen afterwards): rounds of doubling length; after each
round the ladder is re-placed so that every neighbouring pair has the same
estimated swap rejection (equal "barrier"), and per-temperature step sizes
(Robbins–Monro to 0.234 acceptance) and a diagonal preconditioner are tuned.

**Many problems in one run.** `NRPT(..., n_ladders=B, n_groups=G)` with
`GeometricPath(..., grouped=True)` samples G independent posteriors at once (for
example one per dataset): the density is called as `f(x, group)`, and each group
keeps and adapts its own ladder, step sizes and preconditioner. `G = 1` is
bit-identical to the ungrouped sampler.

**Baseline.** `exchange="reversible"` gives the classical randomized-parity scheme
with the identical local kernel (an independent coin per ladder and sweep).

## Benchmarks

All numbers: RTX 3060, float32, same number of target-density evaluations per sweep
for every method (NRPT and reversible PT: B ladders × K temperatures; untempered RWM:
B·K chains), 4096 warmup + 8192 production sweeps, 3 seeds. Every target has an exact
or analytic ground truth. Code: [`benchmarks/`](https://github.com/StarostinV/nrptorch/tree/main/benchmarks); raw records:
[`docs/results/`](https://github.com/StarostinV/nrptorch/tree/main/docs/results); figures: `python docs/figures/make_benchmark_figures.py`.

![Round-trip rate vs number of temperatures](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/fig_lambda.png)

**Why nonreversible swaps.** A round trip is a replica travelling from the reference
to the target and back, the unit in which tempering moves information between modes.
With the deterministic even/odd scheme the round-trip rate rises with the number of
temperatures K and levels off at 1/(2 + 2Λ), where Λ is the global communication
barrier of the path (Syed et al. 2022); with random swap parity it peaks and then
falls towards zero, because each replica's temperature index performs a random walk.
Left: with exact draws at every temperature (the idealised local exploration the
theory assumes), measurements (dots, 3 seeds × 16 ladders) sit on the theoretical
curves (dashed). Right: with the library's random-walk moves, reversible PT still
follows its curve, while NRPT approaches its limit more slowly because consecutive
energies are correlated; at K = 257 it reaches 0.090 of the 0.101 limit, against 0.002
for reversible PT. Script: [`benchmarks/lambda_convergence.py`](https://github.com/StarostinV/nrptorch/blob/main/benchmarks/lambda_convergence.py);
figure: `python docs/figures/make_lambda_figure.py`.

![Mode-weight error](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/fig_mode_weights.png)

**Mode weights.** Error = total variation between the estimated and the true
mode/component weights (exact for Gaussian mixtures via `E_p[r_m(X)] = w_m`).
Up to D = 8, NRPT is the most accurate method on every target, from both starts.
The largest gains over reversible PT are on Gaussian mixtures with random rotated
covariances when all chains start in one mode: at D = 8 the error is 0.04–0.07 for NRPT,
0.28–0.37 for reversible PT and 0.39–0.47 for untempered RWM. Reversible PT completes
essentially no round trips at K = 128 (a random-walk index needs ~K² sweeps per trip).
At D = 16 and D = 32 every method fails (error 0.2–0.8) and NRPT's advantage
disappears: round trips drop to ~0.002 per sweep (D = 16) and 0 (D = 32).

**Unimodal targets.** On a single Gaussian, untempered RWM with B·K chains wins
by 20–40× in ESS per second: NRPT spends most evaluations away from the target.
Tempering pays only when there are modes to cross.

**Diagnostics can lie.** Untempered RWM started in one mode reports R-hat 1.00 and
very high ESS while missing most of the mass (weight error 0.47–0.75). The
benchmark therefore always reports accuracy against the truth, not only ESS/R-hat.

![GPU throughput](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/fig_throughput.png)

**Throughput.** On the GPU the time per sweep is nearly constant (1.7–2 ms) from
8 to 16,384 states for a cheap density, i.e. extra temperatures and ladders are
almost free until the density saturates the device. For such a cheap density the CPU
is still faster at the sizes measured (0.7–1.3 ms up to 2,048 states); the GPU pays off
for expensive densities: with a 3.2M-parameter MLP it stays flat up to ~2,048 states,
where it is ~17× faster than the CPU. In a one-seed screen, ESS per
second kept rising up to K = 256 temperatures — far beyond the CPU rule of thumb
K ≈ 2Λ. Current overhead: eager PyTorch kernel launches (NRPT sweep 2.0 ms vs
0.67 ms for plain RWM at 512 states); compilation is planned.

**Where it fails.** A mixture with a narrow and a wide mode (entropic barrier),
Neal's funnel and the Gaussian mixtures at D ≥ 16 defeat every method here (weight
error 0.2–0.8; funnel mean error ≈ 0.7). Random-walk local moves cannot explore these
geometries at the intermediate temperatures, and the swap scheme cannot compensate.
The local kernel is pluggable, so the next step is NRPT with gradient-based (MALA,
HMC) and differential-evolution explorers, each compared against the same kernel
without tempering.

## Contracts

* Densities map `(N, D) -> (N,)`; other shapes raise `ShapeError`. Targets must be
  batch-separable and deterministic.
* `sample_reference(n, *, generator, device, dtype)` returns exact independent draws
  `(n, D)` from the normalized reference using the given generator.
* Pass `log_likelihood` (prior as reference) or `log_target`, not both.
* `beta = 0` evaluates `log q` exactly; a state with `log q = -inf` has density 0 at
  every temperature; NaN/+inf proposals and swap ratios are rejected and counted
  (`nonfinite="raise"` fails at the end of a call).
* Parity alternates across `warmup`/`sample` calls and checkpoint resume; thinning is
  keyed on the global sweep index, so split or resumed runs retain the same draws.
* Round trips are counted per replica label (reference → target → reference),
  completed trips only.

## Tests

```
pip install -e ".[dev]" && pytest -q
```

116 library tests. Highlights: an independent scalar (loop) implementation that the
vectorized sweep must reproduce exactly from the same random numbers; product-law
invariance from exact tempered draws (means, full cross-covariance, mixed fourth
moments); the adapted barrier against an analytic value (1.866 vs 1.872);
ESS/R-hat against arviz-stats; every fix carries a test that fails when the fix is
reverted. All code was reviewed independently before any
benchmark run.
