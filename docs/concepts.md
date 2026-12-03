# How NRPT works

## Why tempering

A local MCMC kernel (random-walk Metropolis, MALA, HMC) can remain trapped
in one mode of a multimodal target when the transitions between modes are
unlikely, for example when the modes are separated by a region of very low
density. Parallel tempering (Swendsen and Wang, 1986; Geyer, 1991; Hukushima
and Nemoto, 1996) runs replicas of the chain on a sequence of distributions
that interpolates between an easy reference and the target, and lets
neighbouring replicas swap states.

![Tempered densities between a broad reference and a bimodal target](figures/fig_tempering.png)

At small β the tempered distribution is close to the reference, and at β = 0
it can be sampled exactly. In this example the hotter distributions lower the
barrier between the modes. As β increases the modes emerge, and at β = 1 the
distribution is the target. A state that crosses between modes at a hot
temperature can travel down the ladder by swaps. The target chain can therefore
change modes without its own local kernel crossing the valley. Correct mode
proportions still require adequate mixing of the whole ladder.

## Why nonreversible swaps

How states travel along the ladder is set by the swap schedule. In classical
(reversible) parallel tempering, each sweep attempts swaps on randomly chosen
pairs. A replica's temperature index then performs a random walk. Under
efficient local exploration, a trip from the reference to the target and back
takes on the order of K² sweeps for K temperatures. Adding temperatures, which
raises swap acceptance, eventually slows the communication down.

The deterministic even/odd (DEO) scheme (Okabe et al., 2001) alternates swaps
of the pairs (0,1), (2,3), ... with swaps of the pairs (1,2), (3,4), .... An
accepted swap moves a replica one step, and on the next sweep the same replica
faces the next pair in the same direction. It therefore keeps moving in one
direction until a swap is rejected or it reaches an end of the ladder. Syed et
al. (2022) showed that, under efficient local exploration, the round-trip rate
of this nonreversible scheme does not collapse as K grows. Instead the rate per
sweep and ladder converges to 1/(2 + 2Λ), where Λ, the global communication
barrier, depends only on the path from the reference to the target.

![Temperature index of three replicas, NRPT vs reversible PT](figures/fig_index_paths.png)

Above: the temperature of three replicas in one ladder of 16 temperatures,
on the bimodal target from the previous figure, over 300 sweeps. Each sampler
adapted its own ladder and step sizes, and both use random-walk moves with four
local steps per sweep. NRPT replicas
sweep between reference and target. Reversible replicas diffuse.
Script: [`docs/figures/make_explainer_figures.py`](https://github.com/StarostinV/nrptorch/blob/main/docs/figures/make_explainer_figures.py).

## The path

nrptorch samples a target density `p` (known up to a constant) by running
replicas at a ladder of K inverse temperatures

```
0 = beta_0 < beta_1 < ... < beta_{K-1} = 1
```

along the geometric path

```
log pi_beta(x) = log q(x) + beta * s(x),     s = log p - log q
```

between a reference `q` and the target `p`. The reference must be normalized
and exactly sampleable. At `beta = 0` the distribution is `q`; at `beta = 1` it
is `p`. The function `s` is the **score** of the path.

**Bayesian case.** With the prior as reference, `s` is the log-likelihood, and
the path is `prior * likelihood^beta`. Pass the prior's `log_prob` and
`sample`, and the likelihood as `log_likelihood=`. This avoids computing
`log p - log q` and the cancellation that comes with it. For a general target,
pass `log_target=` instead; the score is then `log_target - log_reference`.
Exactly one of the two must be given.

Slot 0 is the reference ("hot") end and slot K-1 is the target ("cold") end.
`sampler.sample` returns the draws held at slot K-1.

## One sweep

A **ladder** holds K replicas, one per temperature. NRPT runs `B` independent
ladders (`n_ladders`) in parallel. One sweep of every ladder is:

1. **Exact reference refresh.** Slot 0 gets a fresh independent draw from `q`.
   No Markov chain runs at `beta = 0`.
2. **Local moves.** At slots 1 to K-1, each replica takes `n_local_steps`
   steps (default 1) of a kernel that leaves `pi_beta` invariant: random-walk
   Metropolis, MALA or HMC. See [Local explorers](guide/explorers.md).
3. **Swaps.** Neighbouring temperatures `i` and `i+1` exchange their states
   with probability

    ```
    min(1, exp((beta_{i+1} - beta_i) * (s(x_i) - s(x_{i+1}))))
    ```

    computed from the cached scores, so swaps need no extra density
    evaluations.

Every step leaves the product of the tempered distributions invariant.

## Deterministic even-odd swaps

Which pairs attempt a swap depends on the sweep:

* even sweeps: pairs (0,1), (2,3), ...
* odd sweeps: pairs (1,2), (3,4), ...

This is the deterministic even-odd (DEO) scheme, the default
(`exchange="deo"`). Accepted swaps move a replica in the same direction on
consecutive sweeps, so replicas travel between reference and target
persistently: a round trip takes O(K) sweeps instead of the O(K^2) of
randomly chosen swap pairs (Syed et al.). The parity alternates across `warmup` and `sample` calls and
across checkpoint resume.

The reversible baseline, `exchange="reversible"`, draws an independent fair
coin per ladder and sweep to choose the parity. The local kernel is identical.
With random parity, a replica's temperature index performs a random walk. The
two schemes differ only in this choice.

## Round trips and the barrier

A **round trip** is a replica going from the reference (slot 0) to the target
(slot K-1) and back. It is the unit in which tempering moves information
between modes. nrptorch counts round trips per replica label, completed trips
only, and reports `round_trip_rate` as completed trips per sweep per ladder.

The **global communication barrier** `Lambda` of the path is the total swap
difficulty between reference and target. It is estimated by the sum of the
mean swap rejections over the K-1 edges (`barrier_estimate`). With
deterministic even-odd swaps and idealized local exploration, the round-trip
rate rises with K and levels off at

```
1 / (2 + 2 * Lambda)
```

(Syed et al., 2022). With random parity it peaks and then falls towards zero.
With the library's random-walk moves, consecutive energies are correlated and
NRPT approaches its limit more slowly.

![Round-trip rate vs number of temperatures](figures/fig_lambda.png)

Left: with exact draws at every temperature (the idealized local exploration
the theory assumes), measurements (dots, 3 seeds x 16 ladders) sit on the
theoretical curves (dashed). Right: with the library's random-walk moves,
reversible PT still follows its curve, while NRPT approaches its limit more
slowly because consecutive energies are correlated; at K = 257 it reaches
0.090 of the 0.101 limit, against 0.002 for reversible PT.

The swap rate does not by itself guarantee mixing. Round trips need both the
swaps (this library's job) and the local kernel to explore each tempered
distribution. When the local kernel cannot explore a temperature (large D,
entropic barriers), swaps cannot compensate; see
[Benchmarks](benchmarks.md#what-would-change-these-results).

## Why a pluggable explorer

NRPT decides how states move between temperatures. The explorer decides how
they move at one temperature. Replacing the explorer does not change the swap
scheme or the reference refresh.

## References

* Swendsen, R. H. and Wang, J.-S. (1986). Replica Monte Carlo simulation of
  spin-glasses. *Physical Review Letters* 57, 2607–2609.
* Geyer, C. J. (1991). Markov chain Monte Carlo maximum likelihood. In
  *Computing Science and Statistics: Proceedings of the 23rd Symposium on the
  Interface*, 156–163.
* Hukushima, K. and Nemoto, K. (1996). Exchange Monte Carlo method and
  application to spin glass simulations. *Journal of the Physical Society of
  Japan* 65, 1604–1608.
* Okabe, T., Kawata, M., Okamoto, Y. and Mikami, M. (2001). Replica-exchange
  Monte Carlo method for the isobaric-isothermal ensemble. *Chemical Physics
  Letters* 335, 435–439. (The deterministic even/odd swap scheme.)
* Earl, D. J. and Deem, M. W. (2005). Parallel tempering: theory,
  applications, and new perspectives. *Physical Chemistry Chemical Physics* 7,
  3910–3916.
* Syed, S., Bouchard-Côté, A., Deligiannidis, G. and Doucet, A. (2022).
  Non-reversible parallel tempering: a scalable highly parallel MCMC scheme.
  *Journal of the Royal Statistical Society Series B* 84(2), 321–350.
  [doi:10.1111/rssb.12464](https://doi.org/10.1111/rssb.12464)
* Surjanovic, N., Syed, S., Bouchard-Côté, A. and Campbell, T. (2022).
  Parallel tempering with a variational reference. *Advances in Neural
  Information Processing Systems 35*.
  [arXiv:2206.00080](https://arxiv.org/abs/2206.00080)
* Surjanovic, N., Biron-Lattes, M., Tiede, P., Syed, S., Campbell, T. and
  Bouchard-Côté, A. (2023). Pigeons.jl: distributed sampling from intractable
  distributions. [arXiv:2308.09769](https://arxiv.org/abs/2308.09769)
  (a Julia implementation of NRPT).
