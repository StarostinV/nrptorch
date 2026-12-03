"""Same sampler with the reversible (random parity) baseline."""
import torch
from nrptorch import NRPT, GeometricPath, RandomWalkMH, DiagNormalReference

D = 2
prior = DiagNormalReference(torch.zeros(D), 3.0 * torch.ones(D))
centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])


def log_likelihood(x):
    d2 = ((x[:, None, :] - centers.to(x)) ** 2).sum(-1)
    return torch.logsumexp(-0.5 * d2 / 0.3**2, dim=1)


path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood)
for exchange in ("deo", "reversible"):
    s = NRPT(path, RandomWalkMH(0.3), n_temperatures=24, n_ladders=8, exchange=exchange, seed=0)
    st = s.initialize()
    st, _ = s.warmup(st, n_sweeps=512, adapt_schedule=True, adapt_local=True)
    r = s.sample(st, n_sweeps=1024)
    print(exchange, "round_trip_rate", round(r.diagnostics["round_trip_rate"], 4))
