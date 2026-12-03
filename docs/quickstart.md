# Quickstart

The shortest route is [`nrptorch.sample`](guide/sample.md): one call, with a
diagnostic report and the log-evidence. This page shows the classes it uses,
which give full control over each step.

The example samples a two-mode posterior in two dimensions. The prior is the
reference distribution; the likelihood is a mixture of two narrow Gaussians
centred at (-2, 0) and (2, 0). It runs on CPU in a few seconds.

```python
--8<-- "docs/examples/quickstart.py"
```

Typical output (values vary with the PyTorch version):

```
samples (1024, 8, 2)
fraction in right mode 0.52
round_trip_rate 0.096
barrier_estimate 2.06
rhat 1.001 ess_bulk 3673
```

## What the steps do

1. `DiagNormalReference` is a normalized reference with exact sampling that
   respects a `torch.Generator`. `prior.log_prob` and `prior.sample` are what
   `GeometricPath` needs.
2. `GeometricPath(..., log_likelihood=...)` defines the path from the prior
   to the posterior. The likelihood maps a batch `(N, D)` to `(N,)`.
3. `NRPT(...)` builds a sampler with `n_ladders` independent ladders of
   `n_temperatures` temperatures each. `RandomWalkMH(step_size=0.3)` is the
   initial local step size; warmup tunes it.
4. `sampler.initialize()` draws every replica from the reference and returns
   an `NRPTState`.
5. `sampler.warmup(...)` runs sweeps, discards the draws, and (with
   `adapt_schedule` and `adapt_local`) adapts the temperatures, step sizes and
   preconditioner. Everything adapted is frozen when warmup returns.
6. `sampler.sample(...)` returns a `SampleResult`:
    * `samples`, shape `(S, B, D)`: the draws at the target temperature, for
      each of the B independent ladders; `thin=2` keeps every second sweep;
    * `state`, a resumable `NRPTState`;
    * `diagnostics`, a dictionary for this call (see
      [Diagnostics](guide/diagnostics.md)).

The posterior here has equal mass in both modes, so the fraction of draws in
the right mode should be near 0.5. Checking such a known quantity is the most
reliable test of a multimodal run; R-hat and ESS alone are not enough.

Next: [how NRPT works](concepts.md), then the [user guide](guide/adaptation.md).
