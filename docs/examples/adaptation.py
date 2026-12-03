"""Adaptation settings and what warmup reports."""
import torch
from nrptorch import (NRPT, GeometricPath, RandomWalkMH, DiagNormalReference,
                      AdaptationConfig, schedule_from_barrier)

D = 2
prior = DiagNormalReference(torch.zeros(D), 3.0 * torch.ones(D))
centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])


def log_likelihood(x):
    d2 = ((x[:, None, :] - centers.to(x)) ** 2).sum(-1)
    return torch.logsumexp(-0.5 * d2 / 0.3**2, dim=1)


path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood)
sampler = NRPT(path, RandomWalkMH(0.3), n_temperatures=12, n_ladders=8, seed=1)
state = sampler.initialize()

cfg = AdaptationConfig(first_round=64, adapt_schedule=True, adapt_step_size=True,
                       adapt_precond=True, damping=0.0)
print("round lengths for 512 sweeps:", cfg.round_lengths(512))
state, info = sampler.warmup(state, n_sweeps=512, adaptation=cfg)

print("rounds:", len(info["rounds"]))
print("barrier per round:", [round(r["barrier"], 2) for r in info["rounds"]])
print("final betas:", [round(b, 3) for b in state.betas.tolist()])
print("final step sizes:", [round(s, 3) for s in state.step_size.tolist()])
print("cumulative barrier:", round(info["cumulative"]["barrier_estimate"], 2))

# the schedule function can also be used on its own
betas = torch.linspace(0, 1, 5, dtype=torch.float64)
rej = torch.tensor([0.05, 0.1, 0.4, 0.8], dtype=torch.float64)
print("new betas:", schedule_from_barrier(betas, rej).tolist())
