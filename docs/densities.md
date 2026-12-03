# Writing densities

`GeometricPath` takes plain Python callables. The rules below are enforced at
run time.

## Shapes and types

* A density maps a batch `(N, D)` to `(N,)`. Any other output shape raises
  `ShapeError`. Return a tensor on the same device as the input; the dtype is
  cast to the input's dtype.
* Targets must be batch-separable (row `n` of the output depends only on row
  `n` of the input) and deterministic.
* `sample_reference(n, *, generator, device, dtype)` must return exact
  independent draws of shape `(n, D)` from the normalized reference, drawn
  with the given `torch.Generator`, on the requested device and dtype.
  `DiagNormalReference.sample` has this signature.

## Reference and score

* Pass `log_likelihood` (the prior is the reference) or `log_target`, not
  both.
* `log_reference` must be normalized, and the reference must cover the support
  of the target.
* At `beta = 0` the tempered density is `log q` exactly. A state with
  `log q = -inf` has density 0 at every temperature.

## Non-finite values

* A proposal whose tempered density is NaN or +inf is rejected and counted
  (`nonfinite_local` in the diagnostics). A proposal with density `-inf` is
  rejected silently, as it has probability zero.
* Swap ratios that are NaN or +inf are rejected and counted
  (`nonfinite_exchange`).
* A reference draw whose `log q` is not finite, or whose score is NaN or +inf,
  is counted (`nonfinite_reference`).
* With `NRPT(..., nonfinite="raise")`, `warmup` and `sample` raise
  `NonFiniteError` at the end of the call if any of these counters is
  non-zero. The default, `"count"`, only counts.

## Gradients

MALA and HMC differentiate the tempered log density with `torch.autograd`.
The log reference and the log likelihood (or log target) must therefore be
differentiable PyTorch operations of `x`. See
[Local explorers](guide/explorers.md).

## Example: a target without a prior split

```python
import torch
from nrptorch import GeometricPath, DiagNormalReference

D = 3
ref = DiagNormalReference(torch.zeros(D), 5.0 * torch.ones(D))

def log_target(x):                         # unnormalized, (N, D) -> (N,)
    return -0.5 * ((x.abs() - 2.0) ** 2).sum(-1) / 0.25

path = GeometricPath(ref.log_prob, ref.sample, log_target=log_target)
```

The reference should be wide enough to cover the target.
