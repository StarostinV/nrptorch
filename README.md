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

Documentation: <https://starostinv.github.io/nrptorch/>. License: MIT.

## Installation

```
pip install nrptorch
```

Requires Python >= 3.10 and PyTorch >= 2.1 (install the CUDA build of PyTorch first
for GPU runs). From source: `pip install -e ".[dev]"`.

## Example

```python
import torch
import nrptorch

prior = torch.distributions.Normal(torch.zeros(2), 3.0)      # N(0, 3^2 I) over R^2
centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])

def log_likelihood(x):                                       # (N, 2) -> (N,), batched
    d2 = ((x[:, None, :] - centers.to(x)) ** 2).sum(-1)
    return torch.logsumexp(-0.5 * d2 / 0.3**2, dim=1)

res = nrptorch.sample(log_likelihood, prior, n_samples=2048, n_temperatures=16,
                      device="cpu")                          # device="cuda" for the GPU
print(res)              # round trips, swap rejection, log-evidence, ESS / R-hat, warnings
res.samples             # (S, ladders, D) draws from the posterior
res.log_evidence        # log marginal likelihood (stepping-stone estimate)
```

`sample` adapts the temperature ladder, step sizes and a diagonal preconditioner
during warmup, then freezes them, and flags runs that should not be trusted (for
example disagreeing ladders, no round trips, or a ladder that is too coarse). The same
run estimates the log-evidence at no extra cost: stepping stone (the default),
reverse stepping stone, and plain and variance-corrected thermodynamic integration,
each with a Monte Carlo standard error, compared against analytic answers in the
[log-evidence guide](https://starostinv.github.io/nrptorch/guide/evidence/). The
explorer can be random-walk Metropolis (default), MALA, HMC, or an ensemble move
(stretch, differential evolution). The [documentation](https://starostinv.github.io/nrptorch/)
covers the underlying classes (`NRPT`, `GeometricPath`, the explorers) for full
control: many posteriors in one run, checkpoints, and custom adaptation. Pyro models run with
`nrptorch.pyro.NRPTPyro` (`pip install "nrptorch[pyro]"`), and models written in Stan
(including posteriordb posteriors) run through BridgeStan with `pip install "nrptorch[stan]"`;
see [what's new](https://starostinv.github.io/nrptorch/changelog/).

## How it works

**Tempering.** A local MCMC kernel can remain trapped in one mode when
transitions between modes are unlikely. Parallel tempering (Swendsen & Wang 1986; Geyer 1991; Hukushima &
Nemoto 1996) runs replicas on a ladder of distributions
π_β ∝ reference^(1−β) · target^β, from an easy reference at β = 0 (sampled exactly
here) to the target at β = 1. Neighbouring replicas swap states, so a state that
changes mode at a hot temperature, where the barrier is lower, can travel down to
the target.

![Tempered densities between a broad reference and a bimodal target](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/fig_tempering.png)

**Nonreversible swaps.** With swaps on randomly chosen pairs (classical, reversible
PT), a replica's temperature performs a random walk: under efficient local
exploration, a round trip from the reference to the target and back takes ~K²
sweeps for K temperatures. Alternating the even pairs (0,1), (2,3), … and the odd
pairs (1,2), (3,4), … (Okabe et al. 2001) makes replicas keep their direction until
a swap is rejected or they reach an end of the ladder. With this nonreversible
scheme the round-trip rate per sweep and ladder converges to 1/(2 + 2Λ) as K grows,
where the communication barrier Λ depends only on the path from reference to
target (Syed et al. 2022).

![Temperature index of three replicas, NRPT vs reversible PT](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/fig_index_paths.png)

*Temperature of three replicas over 300 sweeps, one ladder of 16 temperatures on
the bimodal target above; each sampler adapted its own ladder and step sizes, with
the same random-walk moves (four local steps per sweep).*

![Round-trip rate vs number of temperatures](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/fig_lambda.png)

*Round trips per sweep against the number of temperatures (CPU, float64, 3 seeds ×
16 ladders). Left: exact draws at every temperature, the idealized local
exploration assumed by the theory; measurements sit on the theoretical curves.
Right: the library's random-walk moves on the four-mode mixture from the
animation; the rates fall below the ideal-exploration predictions at small and
intermediate K, and NRPT approaches its limit more slowly (0.090 of 0.101 at
K = 257, against 0.002 for reversible PT). Script:
[`benchmarks/lambda_convergence.py`](https://github.com/StarostinV/nrptorch/blob/main/benchmarks/lambda_convergence.py).*

More detail: [How NRPT works](https://starostinv.github.io/nrptorch/concepts/).

## Benchmarks

Targets with exact ground truth, compared at equal target-density evaluations per
sweep (NRPT and reversible PT: B ladders × K temperatures; untempered random-walk
Metropolis: B·K chains), all with one random-walk step per sweep, 4096 warmup +
8192 sweeps, 3 seeds, RTX 3060.

![Mode-weight error](https://raw.githubusercontent.com/StarostinV/nrptorch/main/docs/figures/fig_mode_weights.png)

In this setup NRPT had the lowest median mode-weight error on every Gaussian
mixture up to D = 8 (at D = 8, from a one-mode start: 0.04–0.07, against 0.28–0.37
for reversible PT and 0.39–0.47 for untempered sampling). These results depend on
the configuration: at D ≥ 16, with one random-walk step per sweep, NRPT completed
almost no round trips and no method recovered the weights; on a unimodal Gaussian,
untempered sampling was more efficient. The
[benchmarks page](https://starostinv.github.io/nrptorch/benchmarks/) gives every setting, the throughput
measurements, and the options (gradient-based explorers, more local steps, more
temperatures, a better reference) that address each case.

## References

- Swendsen, R. H. & Wang, J.-S. (1986). Replica Monte Carlo simulation of spin-glasses. *Phys. Rev. Lett.* 57, 2607–2609.
- Geyer, C. J. (1991). Markov chain Monte Carlo maximum likelihood. *Computing Science and Statistics: Proc. 23rd Symposium on the Interface*, 156–163.
- Hukushima, K. & Nemoto, K. (1996). Exchange Monte Carlo method and application to spin glass simulations. *J. Phys. Soc. Jpn.* 65, 1604–1608.
- Okabe, T., Kawata, M., Okamoto, Y. & Mikami, M. (2001). Replica-exchange Monte Carlo method for the isobaric-isothermal ensemble. *Chem. Phys. Lett.* 335, 435–439.
- Syed, S., Bouchard-Côté, A., Deligiannidis, G. & Doucet, A. (2022). Non-reversible parallel tempering: a scalable highly parallel MCMC scheme. *J. R. Stat. Soc. B* 84(2), 321–350. [doi:10.1111/rssb.12464](https://doi.org/10.1111/rssb.12464)
- Surjanovic, N., Syed, S., Bouchard-Côté, A. & Campbell, T. (2022). Parallel tempering with a variational reference. *NeurIPS 35*. [arXiv:2206.00080](https://arxiv.org/abs/2206.00080)
- Surjanovic, N., Biron-Lattes, M., Tiede, P., Syed, S., Campbell, T. & Bouchard-Côté, A. (2023). Pigeons.jl: distributed sampling from intractable distributions. [arXiv:2308.09769](https://arxiv.org/abs/2308.09769)
