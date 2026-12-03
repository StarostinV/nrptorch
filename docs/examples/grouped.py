"""Four posteriors in one run: one group per dataset (here: per shift)."""
import torch
from nrptorch import NRPT, GeometricPath, RandomWalkMH, DiagNormalReference

D = 2
G = 4
B = 8
prior = DiagNormalReference(torch.zeros(D), 4.0 * torch.ones(D))
shift = torch.tensor([0.0, 0.5, 1.0, 1.5])            # one shift per group


def log_likelihood(x, group):                          # group: (N,) int64
    c = shift.to(x)[group][:, None]                    # (N, 1)
    m1 = ((x - (c + 2.0)) ** 2).sum(-1)
    m2 = ((x - (c - 2.0)) ** 2).sum(-1)
    return torch.logsumexp(torch.stack([-0.5 * m1, -0.5 * m2], -1) / 0.3**2, -1)


path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood, grouped=True)
sampler = NRPT(path, RandomWalkMH(0.3), n_temperatures=12, n_ladders=B, n_groups=G, seed=0)
state = sampler.initialize()
state, _ = sampler.warmup(state, n_sweeps=512, adapt_schedule=True, adapt_local=True)
res = sampler.sample(state, n_sweeps=512)

print("betas shape", tuple(state.betas.shape))                 # (G, K)
print("group barrier", [round(v, 2) for v in res.diagnostics["group_barrier_estimate"].tolist()])
print("group round-trip rate", [round(v, 3) for v in res.diagnostics["group_round_trip_rate"].tolist()])
per_group = res.samples.view(512, G, B // G, D)        # ladders are contiguous per group
print("per-group samples", tuple(per_group.shape))         # (S, G, B/G, D)
