# Adaptation

Adaptation happens only in `NRPT.warmup`. All adapted parameters are frozen
when warmup returns; `sample` never changes them. Adaptation tunes three things:

* the **temperature schedule** (the ladder `betas`),
* the per-temperature **step sizes** of the local explorer,
* a diagonal **preconditioner**, one vector per temperature.

## Quick switches

```python
state, info = sampler.warmup(state, n_sweeps=4096, adapt_schedule=True, adapt_local=True)
```

`adapt_schedule` adapts the ladder. `adapt_local` adapts the step sizes and the
preconditioner together. With neither flag and no `adaptation=`, warmup just
runs sweeps and discards the draws (see the return-value note below).

## AdaptationConfig

For full control pass an `AdaptationConfig` as `adaptation=`; it overrides the
two flags.

```python
--8<-- "docs/examples/adaptation.py"
```

Output (values vary):

```
round lengths for 512 sweeps: [64, 128, 320]
rounds: 3
barrier per round: [1.92, 2.01, 2.01]
final betas: [0.0, 0.01, 0.021, 0.039, 0.062, 0.096, 0.147, 0.216, 0.308, 0.444, 0.676, 1.0]
...
```

Main fields (defaults in parentheses):

| Field | Meaning |
| --- | --- |
| `adapt_schedule` (True) | re-place the ladder by equal barrier |
| `adapt_step_size` (True) | Robbins-Monro step-size tuning |
| `adapt_precond` (True) | diagonal preconditioner |
| `first_round` (128) | length of the first round; rounds double |
| `discard_frac` (0.25) | fraction of each round discarded from its statistics |
| `target_accept` (None) | local acceptance target; `None` uses the explorer's own |
| `damping` (0.0) | new betas = (1 - damping) * proposed + damping * old |
| `min_step`, `max_step` | bounds on the step size |
| `precond_floor`, `precond_prior_n` | shrinkage of the preconditioner towards a floor |
| `barrier_floor`, `min_spacing` | numerical safeguards of the schedule |

Invalid values raise `ValueError` when the config is created.

## Rounds

Warmup is split into rounds of geometrically growing length: `first_round`,
`2*first_round`, and so on. Leftover sweeps are added to the last round
(`cfg.round_lengths(n)` returns the split). In each round the first
`discard_frac` of the sweeps re-equilibrate after the previous round's change
and are excluded from that round's statistics.

At the end of every round except the last:

* **Schedule.** The mean swap rejection of every edge gives a cumulative
  barrier along the ladder. The new ladder, with the same number of
  temperatures, is placed at equally spaced values of the cumulative barrier,
  so every neighbouring pair has the same estimated rejection ("equal
  barrier").
* **Preconditioner.** Per-temperature coordinate variances of the round's
  draws, shrunk towards `precond_floor`. Step sizes are reset to the
  explorer's default for the dimension.

The last round never changes the schedule or the preconditioner, so the step
sizes are tuned on the frozen production ladder. Use enough sweeps that the
last round is long.

Step sizes adapt in every sweep of every round: a Robbins-Monro update on the
log scale drives the acceptance rate at each temperature towards the target
(RWM 0.234, MALA 0.574, HMC 0.8 unless `target_accept` is set).

With slot-parameter groups (see [Many posteriors at once](groups.md)) every
group is adapted from its own ladders only.

## What warmup returns

`warmup` returns `(state, info)`. The returned state has its diagnostic
counters reset.

* With adaptation, `info` is a dictionary with keys `rounds` (one record per
  round with `betas`, `edge_rejection`, `barrier`, `step_size`,
  `local_accept_rate`, `round_trip_rate`, `new_betas`), `final_round` and
  `cumulative` (the diagnostics summary of the whole warmup).
* Without adaptation, `info` is the diagnostics summary itself.

Inspect the per-round `barrier` and `edge_rejection`: a barrier that keeps
growing between rounds, or edge rejections far from equal in the last round,
mean that the schedule has not settled and warmup should be longer.

## Fixed schedules

You can pass your own ladder instead of adapting:

```python
sampler = NRPT(path, explorer, betas=[0.0, 0.01, 0.05, 0.2, 0.5, 1.0], n_ladders=8)
```

`betas` must be strictly increasing from 0 to 1 (also after casting to the
sampler dtype). Pass either `n_temperatures` (a linear grid) or `betas`; if
both are given they must agree. A linear grid is rarely a good schedule.

## schedule_from_barrier

The schedule computation is available as a function:
`schedule_from_barrier(betas, rejection)` returns an equal-barrier ladder of
the same size from per-edge rejection estimates. See the example above.
