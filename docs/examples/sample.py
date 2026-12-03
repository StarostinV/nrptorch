"""One-call sampling: a two-mode posterior with a torch prior (docs/guide/sample.md)."""
import torch

import nrptorch

prior = torch.distributions.Normal(torch.zeros(2), 3.0)  # N(0, 3^2 I) over R^2
centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])


def log_likelihood(x):  # (N, 2) -> (N,)
    d2 = ((x[:, None, :] - centers.to(x)) ** 2).sum(-1)
    return torch.logsumexp(-0.5 * d2 / 0.3 ** 2, dim=1)


res = nrptorch.sample(log_likelihood, prior, n_samples=2048, warmup=1024, n_temperatures=16,
                      names=["a", "b"], seed=0)
print(res)                                   # summary table and any warnings
print(res.samples.shape)                     # (2048, 8, 2): draws x ladders x D
print(float((res.samples[..., 0] > 0).float().mean()))  # fraction in the right mode, exact 0.5
print(res.log_evidence)                      # log marginal likelihood (stepping stone)
