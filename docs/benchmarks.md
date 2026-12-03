# Benchmarks

The benchmarks compare samplers on targets with an exact or analytic ground
truth, so accuracy can be measured directly instead of being inferred from
ESS or R-hat. Every result below holds **for the stated configuration**: the
local kernel, the number of local steps, the ladder size, the reference and the
run length. None of them is a general statement about what parallel tempering,
or NRPT in particular, can or cannot do. The last section lists settings that
could change each result.

Code: [`benchmarks/`](https://github.com/StarostinV/nrptorch/tree/main/benchmarks);
raw records: [`docs/results/`](https://github.com/StarostinV/nrptorch/tree/main/docs/results);
figures: `python docs/figures/make_benchmark_figures.py`.

## Setup

Unless a section states otherwise:

* RTX 3060, float32;
* local kernel: random-walk Metropolis (RWM), one step per sweep, with an
  adapted step size and diagonal preconditioner;
* reference: a diagonal Gaussian;
* the same number of target-density evaluations per sweep for every method:
  NRPT and reversible PT run B ladders × K temperatures, and untempered RWM runs
  B·K independent chains;
* 4096 warmup sweeps and 8192 production sweeps, 3 seeds.

## Round trips versus the number of temperatures

![Round-trip rate vs number of temperatures](figures/fig_lambda.png)

Setup (differs from the default):
* CPU, float64, 16 ladders, 3 seeds per point;
* 4096 adaptive warmup sweeps, then burn-in until every replica has visited the
  reference;
* 32,768 measured sweeps, raised to max(32,768, 4(K−1)²) for reversible PT.

Targets:
* Left: a 4-D Gaussian with exact draws at every temperature, the idealized
  local exploration that the theory assumes.
* Right: the 2-D four-mode mixture from the animation, with the library's RWM
  moves.

With ideal local moves, the measured rates (dots) sit on the theoretical curves
(dashed; Syed et al., 2022). NRPT rises to its limit 1/(2 + 2Λ), while
reversible PT peaks and then decays. With RWM moves, both samplers stay below
the ideal-exploration predictions at small and intermediate K. For example, at
K = 17 reversible PT reaches 0.0169 against a prediction of 0.0237. This is
consistent with incomplete decorrelation of the energies between sweeps.
Reversible PT approaches its curve at large K, and NRPT approaches its limit
more slowly: at K = 257 it reaches 0.090 of the 0.101 limit, against 0.002 for
reversible PT. Script:
[`benchmarks/lambda_convergence.py`](https://github.com/StarostinV/nrptorch/blob/main/benchmarks/lambda_convergence.py).

## Mode weights on multimodal targets

![Mode-weight error](figures/fig_mode_weights.png)

The error is the total variation between the estimated and the true mode or
component weights. For Gaussian mixtures it is exact, via `E_p[r_m(X)] = w_m`.
The mixtures have random rotated covariances, unequal widths and unequal
weights.

* **Mixtures up to D = 8.** NRPT had the lowest median weight error on every
  tested mixture, from both starts. The largest gap appears when all chains
  start in one mode. At D = 8 the error was 0.04–0.07 for NRPT, 0.28–0.37 for
  reversible PT and 0.39–0.47 for untempered RWM. At K = 128, reversible PT
  completed almost no round trips.
* **Double well (D = 5).** All methods were accurate. Untempered RWM had a
  slightly lower median error than NRPT: 0.0037 against 0.0041 from the
  reference start, and 0.0020 against 0.0029 from a one-mode start.
* **Mixtures at D = 16 and D = 32.** No method recovered the weights (error
  0.2–0.8). NRPT completed almost no round trips: about 0.002 per sweep at
  D = 16 and 0 at D = 32.
* **Narrow/wide mixture and Neal's funnel.** Accuracy was also poor (funnel
  mean error about 0.7), even though NRPT completed round trips at about 0.07
  and 0.06 per sweep per ladder. The failure is therefore not a lack of round
  trips. The cause has not been isolated; the likely candidate is the RWM
  exploration at the coldest temperatures.

## Unimodal targets

On a single Gaussian with this budget, untempered RWM with B·K chains reached
20–40× higher ESS per second than NRPT. NRPT spends most of its evaluations at
β < 1, and with a single mode there is nothing for them to bridge. Tempering
earns its cost when the target has separated modes or a rugged landscape. The
barrier estimate Λ reported by the sampler measures how much tempering the path
needs: a Λ near zero means the reference already overlaps the target.

## Diagnostics need ground truth

Untempered RWM started in one mode reported R-hat 1.00 and very high ESS while
missing most of the mass (weight error 0.47–0.75). R-hat assesses agreement
between chains, and ESS estimates the effective number of draws after
accounting for autocorrelation. Neither can detect modes that no chain has
visited. The benchmarks therefore always report accuracy against the truth.
See [Diagnostics](guide/diagnostics.md).

## Throughput

![GPU throughput](figures/fig_throughput.png)

Setup: no adaptation and no sample storage, seed 0. For the Gaussian, 20
untimed sweeps were followed by 200 timed ones; for the MLP, 50 timed sweeps.

* **Cheap density.** On the GPU, the time per sweep was nearly constant
  (1.7–2 ms) from 8 to 16,384 states, so extra temperatures and ladders cost
  almost nothing until the density saturates the device. The CPU was still
  faster at the sizes measured: 0.7–1.3 ms up to 2,048 states.
* **3.2M-parameter MLP density.** The GPU time stayed flat up to about 2,048
  states, where the GPU was about 17× faster than the CPU.
* **Allocation screen (one seed).** ESS per second increased through K = 256
  temperatures for the Gaussian and the separated-mixture targets. On the
  funnel it was non-monotonic for some ladder counts.
* **NRPT against plain RWM.** At 512 states on the funnel, the median
  production time was 2.0 ms per sweep for NRPT and 0.67 ms for RWM. These
  timings do not isolate where the overhead comes from.

## What could change these results

Round trips need two things:
* swaps between neighbouring temperatures, which the even/odd scheme makes
  efficient;
* local moves that decorrelate the state at each temperature.

Accurate mode weights also need adequate exploration at the target temperature
itself. Options, by the problem they address:

| Problem | Options in nrptorch |
|---|---|
| Local moves too slow in higher dimension | gradient-based explorers (`MALA`, `HMC`, see [Local explorers](guide/explorers.md)); more local steps per sweep (`n_local_steps`) |
| Strongly varying scales (funnels) | a reparametrization of the model (e.g. non-centred); gradient explorers with the adapted preconditioner |
| Large barrier Λ | more temperatures (cheap on the GPU, see the throughput section); a reference closer to the target (any normalized, exactly sampleable density can be used; see Surjanovic et al., 2022 for a variational reference) |
| Too few round trips for the precision needed | longer runs; more ladders (`n_ladders`) |

The allocation screen varied the numbers of temperatures and ladders. The
other changes in the table were not benchmarked here. Treat them as
directions, not as measured improvements.

## References

* Syed, S., Bouchard-Côté, A., Deligiannidis, G. and Doucet, A. (2022).
  Non-reversible parallel tempering: a scalable highly parallel MCMC scheme.
  *Journal of the Royal Statistical Society Series B* 84(2), 321–350.
  [doi:10.1111/rssb.12464](https://doi.org/10.1111/rssb.12464)
* Surjanovic, N., Syed, S., Bouchard-Côté, A. and Campbell, T. (2022).
  Parallel tempering with a variational reference. *Advances in Neural
  Information Processing Systems 35*.
  [arXiv:2206.00080](https://arxiv.org/abs/2206.00080)
