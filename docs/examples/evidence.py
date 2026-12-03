"""Log-evidence of a conjugate Gaussian model against its analytic value (docs/guide/evidence.md)."""
import math

import torch

import nrptorch

D, ref, mu, s = 4, 3.0, 2.0, 0.2
prior = torch.distributions.Normal(torch.zeros(D, dtype=torch.float64), ref)


def log_likelihood(x):  # one observation mu per coordinate, noise sd s
    return torch.distributions.Normal(x, s).log_prob(torch.tensor(mu, dtype=x.dtype)).sum(-1)


exact = D * (-0.5 * mu ** 2 / (ref ** 2 + s ** 2) - 0.5 * math.log(2 * math.pi * (ref ** 2 + s ** 2)))
for K in (8, 32):
    res = nrptorch.sample(log_likelihood, prior, n_temperatures=K, n_samples=4000, warmup=2048,
                          dtype=torch.float64, seed=0, warn=False)
    d = res.diagnostics
    print(f"K={K:2d}  forward {d['log_evidence']:.3f}  backward {d['log_evidence_backward']:.3f}  "
          f"se {d['log_evidence_se']:.3f}  exact {exact:.3f}")
