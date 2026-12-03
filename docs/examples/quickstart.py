"""Sample a bimodal posterior with NRPT (Bayesian case: prior = reference)."""
import torch
from nrptorch import NRPT, GeometricPath, RandomWalkMH, DiagNormalReference
from nrptorch import diagnostics as dg

D = 2
prior = DiagNormalReference(torch.zeros(D), 3.0 * torch.ones(D))   # N(0, 3^2 I)
centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])


def log_likelihood(x):                      # (N, D) -> (N,)
    d2 = ((x[:, None, :] - centers.to(x)) ** 2).sum(-1)        # (N, 2)
    return torch.logsumexp(-0.5 * d2 / 0.3**2, dim=1)


path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood)
sampler = NRPT(path, RandomWalkMH(step_size=0.3), n_temperatures=16, n_ladders=8,
               device="cpu", dtype=torch.float32, seed=0)
state = sampler.initialize()
state, info = sampler.warmup(state, n_sweeps=1024, adapt_schedule=True, adapt_local=True)
result = sampler.sample(state, n_sweeps=2048, thin=2)

print("samples", tuple(result.samples.shape))
print("fraction in right mode", float((result.samples[..., 0] > 0).float().mean()))
print("round_trip_rate", result.diagnostics["round_trip_rate"])
print("barrier_estimate", result.diagnostics["barrier_estimate"])
x0 = result.samples[..., 0].cpu()
print("rhat", dg.rhat(x0), "ess_bulk", dg.ess_bulk(x0))
