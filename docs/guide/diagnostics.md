# Diagnostics

There are two kinds of diagnostics:

* **Sampler diagnostics**, counted during `warmup` and `sample` and returned as
  a dictionary: swap rejection, round trips, local acceptance, non-finite
  counters.
* **Convergence statistics** (ESS, R-hat) computed from the draws, in
  `nrptorch.diagnostics`.

```python
--8<-- "docs/examples/diagnostics.py"
```

Output (values vary):

```
n_sweeps 2048
edge_rejection [0.17, 0.12, 0.14, 0.13, 0.13, 0.13, 0.15, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.13]
barrier_estimate 2.06
round_trip_rate 0.0964 predicted 0.1474
round_trips_per_ladder [202, 202, 207, 190, 190, 193, 201, 194]
nonfinite 0 0 0
rhat 1.001 ess_bulk 3657 ess_tail 7730 ess_mean 2954
{'a': 1.001, 'b': 1.002}
```

## The diagnostics dictionary

`SampleResult.diagnostics` covers the sweeps of that `sample` call only. The
state keeps accumulating; `sampler.reset_diagnostics(state)` zeroes the
counters.

| Key | Meaning |
| --- | --- |
| `n_sweeps` | sweeps in this call |
| `edge_attempts`, `edge_accept_rate`, `edge_mean_accept_prob` | swap statistics per edge, shape `(K-1,)`; edge `i` joins slots `i` and `i+1` |
| `edge_rejection` | mean swap rejection `1 - alpha` per edge, shape `(K-1,)` |
| `barrier_estimate` | sum of `edge_rejection`: the estimate of the global barrier |
| `local_accept_rate` | acceptance rate per slot, shape `(K,)`; slot 0 is NaN (never explored) |
| `round_trips_per_ladder` | completed round trips, shape `(B,)` |
| `round_trip_rate` | completed trips per sweep per ladder |
| `predicted_round_trip_rate` | `1 / (2 + 2 * sum r_i / (1 - r_i))` for the measured rejections `r_i`; only with `exchange="deo"` and finite rejections |
| `nonfinite_local`, `nonfinite_exchange`, `nonfinite_reference` | counters of non-finite values |
| `group_*` | per-group versions when `n_groups > 1`; see [Many posteriors at once](groups.md) |

`warmup` returns the same quantities in its `info`
(see [Adaptation](adaptation.md)).

## What to look at

1. **Edge rejection.** After adaptation the rejections should be roughly
   equal across edges. A single edge with rejection near 1 is a wall: no
   replica crosses it.
2. **Round-trip rate.** A rate of zero (or `round_trips_per_ladder` all zero)
   means that no replica travelled from the reference to the target and back.
   The draws cannot then be trusted to cover modes that were not visited from
   the reference. The benchmarks show this regime at D = 32.
3. **Barrier and the predicted rate.** The prediction assumes idealized local
   exploration. A measured rate below the prediction, as in the example,
   points to slow local exploration at some temperatures (compare
   `local_accept_rate` per slot).
4. **Local acceptance.** Rates far from the explorer's target at some slots
   after warmup mean the step size could not be tuned there.
5. **Non-finite counters.** Non-zero counts mean the density returned NaN or
   +inf at proposals, swaps or reference draws. Use `nonfinite="raise"` to
   fail loudly.

## ESS and R-hat

Functions in `nrptorch.diagnostics` take draws of **one scalar quantity**
with shape `(S, C)`: S draws from each of C independent chains. Use the cold
draws of the independent ladders as chains:

```python
from nrptorch import diagnostics as dg
x0 = result.samples[..., 0]          # (S, B): coordinate 0, B ladders
dg.rhat(x0)
dg.ess_bulk(x0)
```

Never pass interacting replicas or different temperatures as chains.

* `rhat`: the maximum of the rank-normalized split R-hat on the draws and on
  the folded draws (Vehtari et al., 2021).
* `ess_bulk`, `ess_tail`, `ess_mean`: bulk, tail and mean effective sample
  size. `ess_bulk` matches arviz-stats on non-constant input.
* `summarize(samples, names=None)`: per-coordinate dictionary of all four for
  `(S, B, D)` draws.

Edge cases: constant input gives NaN; chains that are frozen at different
values give R-hat = inf; NaN or inf in the draws raises `ValueError`. Tensors
are moved to the host, so call these outside hot loops.

## Why not to trust R-hat alone

R-hat and ESS measure agreement between chains and autocorrelation within
them. They cannot detect a mode that no chain has visited. In the benchmarks,
untempered RWM started in one mode reports R-hat 1.00 and very high ESS while
missing most of the mass (weight error 0.47-0.75).

Independent ladders can agree on a wrong answer for the same reason. Combine
R-hat and ESS with:

* the round-trip rate and the per-edge rejections above;
* quantities with a known answer (for a symmetric posterior, equal mode
  weights);
* runs from different seeds and with different numbers of temperatures.
