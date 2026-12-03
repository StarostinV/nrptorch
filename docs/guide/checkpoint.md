# Checkpoint and resume

`sampler.checkpoint(state)` returns a dictionary with the state, the sampler
configuration and the state of all random number generators.
`sampler.restore(ckpt)` loads it into a sampler built with the same settings
and returns the state. A resumed run continues exactly as an uninterrupted
run would have.

```python
--8<-- "docs/examples/checkpoint.py"
```

Output:

```
identical to uninterrupted run: True
```

What is stored: the replicas and their cached log densities, replica labels,
ladder, step sizes, preconditioner, the exchange parity, the sweep index, all
diagnostic counters (including round-trip progress), and the RNG states.

What is not stored: the path (your density functions) and the explorer object.
Build them again before restoring.

## Compatibility checks

`restore` raises `ValueError` if the checkpoint version is not supported, or if
any of these differ between the checkpoint and the sampler: number of
temperatures K, number of ladders B, number of groups G, `n_local_steps`,
`exchange`, `dtype`, the explorer name, and the explorer's settings (for HMC:
`n_leapfrog` and `jitter`). The ladder `betas` come from the checkpoint,
including adapted ones.

## Resuming and thinning

The parity of the swap schedule alternates across `warmup` and `sample` calls
and across resume. Thinning is keyed on the global sweep index, not on the
call: `sample(state, n, thin=4)` keeps the draw after sweep `i` when `i` is a
multiple of 4. Split or resumed runs therefore retain the same draws as an
uninterrupted run, as the example shows.

## Practical notes

* The checkpoint loads with `torch.load(..., weights_only=True)` in the
  example above.
* Run `sample` in chunks and save a checkpoint between them to protect long
  runs. Draws returned by earlier calls must be saved by you; the checkpoint
  holds the state, not the draws.
* The `diagnostics` of a `SampleResult` cover one call. The counters in the
  state accumulate over resumes until you call `sampler.reset_diagnostics`.
