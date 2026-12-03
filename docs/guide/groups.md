# Many posteriors at once

`n_groups = G` splits the `n_ladders = B` ladders into G contiguous groups of
`B / G` ladders. Each group is a separate target, for example one dataset.
Each group keeps and adapts its own ladder, step sizes and preconditioner;
ladders never interact. `n_groups` must divide `n_ladders`.

Use a **grouped path**: `GeometricPath(..., grouped=True)`. The likelihood (or
target) is then called as `f(x, group)`, where `group` is an `(N,)` int64
tensor with each row's group. The reference is shared by all groups and is
called as `log_reference(x)`. A grouped path requires `n_groups > 1` and the
other way round.

```python
--8<-- "docs/examples/grouped.py"
```

Output (values vary):

```
betas shape (4, 12)
group barrier [2.3, 2.32, 2.23, 2.31]
group round-trip rate [0.067, 0.064, 0.058, 0.06]
per-group samples (512, 4, 2, 2)
```

## Layout

* `state.betas` has shape `(G, K)`; `step_size` has shape `(G, K)` and
  `precond_diag` `(G, K, D)`. Ungrouped, they have shapes `(K,)`, `(K,)`,
  `(K, D)`.
* `result.samples` has shape `(S, B, D)`. Ladder `b` belongs to group
  `b // (B / G)`, so `samples.view(S, G, B // G, D)` separates the groups.
* The diagnostics gain `group_edge_rejection` (G, K-1),
  `group_barrier_estimate` (G,), `group_round_trip_rate` (G,) and, with
  deterministic even-odd swaps, `group_predicted_round_trip_rate` (G,).
  `predicted_round_trip_rate` is then the mean of the per-group predictions.
  The pooled `edge_rejection` and `barrier_estimate` still exist but mix the
  groups; use the group versions.

## Advice

* Each group needs at least a few ladders for R-hat and ESS to be meaningful;
  the ESS and R-hat functions take the ladders of **one** group as chains.
* `G = 1` is bit-identical to the ungrouped sampler.
* The reference is shared, so it must cover all targets.
