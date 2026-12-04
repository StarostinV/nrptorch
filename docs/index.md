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
* random-walk Metropolis, MALA, HMC and ensemble moves (stretch,
  differential evolution) as local explorers, alone or combined;
* log-evidence from every run (stepping stone and thermodynamic integration);
* Pyro models, and Stan models and posteriordb posteriors through BridgeStan;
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

* [What's new](changelog.md) in 0.2.0 (in development): `nrptorch.sample`,
  log-evidence, ensemble explorers, Pyro and Stan models.

* [Installation](installation.md) and the [quickstart](quickstart.md).
* [How NRPT works](concepts.md): why tempering helps on multimodal targets and
  why nonreversible swaps scale, with references.
* [Benchmarks](benchmarks.md): accuracy against ground truth, with the setup
  each result depends on.
* The [user guide](guide/adaptation.md) for adaptation, explorers, grouped
  runs, diagnostics and checkpoints.
