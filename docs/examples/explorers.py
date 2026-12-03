"""Gradient-based local explorers."""
import torch
from nrptorch import NRPT, GeometricPath, MALA, HMC, DiagNormalReference

D = 4
prior = DiagNormalReference(torch.zeros(D), 3.0 * torch.ones(D))
centers = torch.tensor([[-2.0] * D, [2.0] * D])


def log_likelihood(x):
    d2 = ((x[:, None, :] - centers.to(x)) ** 2).sum(-1)
    return torch.logsumexp(-0.5 * d2 / 0.5**2, dim=1)


# grad_chunk bounds autograd memory: rows are differentiated in chunks of this size
path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood, grad_chunk=64)

for explorer in (MALA(step_size=0.3), HMC(step_size=0.1, n_leapfrog=8, jitter=True)):
    sampler = NRPT(path, explorer, n_temperatures=12, n_ladders=8, seed=0)
    state = sampler.initialize()
    state, _ = sampler.warmup(state, n_sweeps=256, adapt_schedule=True, adapt_local=True)
    res = sampler.sample(state, n_sweeps=256)
    acc = res.diagnostics["local_accept_rate"]
    print(explorer.name, "samples", tuple(res.samples.shape),
          "mean local accept (slots 1..K-1)", round(float(acc[1:].mean()), 2),
          "nonfinite_local", res.diagnostics["nonfinite_local"])
