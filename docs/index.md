# nrptorch

nrptorch is a PyTorch library for nonreversible parallel tempering (NRPT). It
samples continuous, unnormalized densities, in particular multimodal Bayesian
posteriors. Many independent tempering ladders, all temperatures and all local
moves run as one batch on the device.

What the library provides:

* deterministic even-odd (DEO) swaps between neighbouring temperatures, with
  an exact fresh draw from the reference at the hottest temperature
  (beta = 0) in every sweep;
* adaptive temperature schedules (equal estimated swap rejection per edge),
  per-temperature step sizes and a diagonal preconditioner;
* random-walk Metropolis, MALA and HMC as local explorers;
* many independent posteriors (for example one per dataset) in one run;
* diagnostics that report when a run should not be trusted: swap rejection
  per edge, round-trip rate, barrier estimate, non-finite counters, and
  ESS and R-hat across independent ladders;
* exact checkpoint and resume.

![Nonreversible vs reversible parallel tempering on a 2-D Gaussian mixture](figures/nrpt_gmm2d.gif)

*Nonreversible and reversible parallel tempering differ only in the swap
schedule (alternating even/odd pairs vs a random parity each sweep): same 32
temperatures, same tuning (a separate pilot run), same local moves, same
budget. The animation shows the whole run: at sweep 0 every chain sits in one
mode of a four-mode mixture. Bars: estimated weights (outlines: true weights).
Right: error of the weights over sweeps; "no tempering" is 256 random-walk
chains with the same density evaluations. Over 4 seeds the error after 1,200
sweeps is 0.09 [0.057, 0.108] for NRPT and 0.34 [0.31, 0.38] for reversible
PT.*

## Where to start

* [Installation](installation.md) and the [quickstart](quickstart.md).
* [How NRPT works](concepts.md) for the model behind the options.
* The [user guide](guide/adaptation.md) for adaptation, explorers, grouped
  runs, diagnostics and checkpoints.

## When tempering helps, and when it does not

All numbers below: RTX 3060, float32, the same number of target-density
evaluations per sweep for every method (NRPT and reversible PT: B ladders x K
temperatures; untempered random-walk Metropolis, RWM: B*K chains), 4096 warmup
and 8192 production sweeps, 3 seeds. Every target has an exact or analytic
ground truth. Code is in
[`benchmarks/`](https://github.com/StarostinV/nrptorch/tree/main/benchmarks);
raw records are in
[`docs/results/`](https://github.com/StarostinV/nrptorch/tree/main/docs/results).

**Multimodal targets up to D = 8.** Error is the total variation between the
estimated and the true mode or component weights. Up to D = 8, NRPT is the most
accurate method on every target, from both starts. The largest gains over
reversible PT are on Gaussian mixtures with random rotated covariances when
all chains start in one mode: at D = 8 the error is 0.04-0.07 for NRPT,
0.28-0.37 for reversible PT and 0.39-0.47 for untempered RWM.

![Mode-weight error](figures/fig_mode_weights.png)

**Unimodal targets.** On a single Gaussian, untempered RWM with B*K chains
wins by 20-40x in ESS per second: NRPT spends most evaluations away from the
target. Tempering pays only when there are modes to cross.

**Where it fails.** A mixture with a narrow and a wide mode (entropic
barrier), Neal's funnel and the Gaussian mixtures at D >= 16 defeat every
method tested (weight error 0.2-0.8; funnel mean error about 0.7). At D = 16
and D = 32 NRPT's advantage disappears: round trips drop to about 0.002 per
sweep (D = 16) and 0 (D = 32). Random-walk local moves cannot explore these
geometries at the intermediate temperatures, and the swap scheme cannot
compensate. The local explorer is pluggable; gradient-based explorers (MALA,
HMC) are available, but no benchmark claim is made for them here.

**Diagnostics can lie.** Untempered RWM started in one mode reports R-hat 1.00
and very high ESS while missing most of the mass (weight error 0.47-0.75).
The benchmarks therefore report accuracy against the truth, not only
ESS and R-hat. See [Diagnostics](guide/diagnostics.md).
