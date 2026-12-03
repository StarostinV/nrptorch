"""Diagnostics reported by NRPT and the host-side ESS/R-hat helpers."""
import torch
from nrptorch import NRPT, GeometricPath, RandomWalkMH, DiagNormalReference
from nrptorch import diagnostics as dg

D = 2
prior = DiagNormalReference(torch.zeros(D), 3.0 * torch.ones(D))
centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])


def log_likelihood(x):
    d2 = ((x[:, None, :] - centers.to(x)) ** 2).sum(-1)
    return torch.logsumexp(-0.5 * d2 / 0.3**2, dim=1)


path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood)
sampler = NRPT(path, RandomWalkMH(0.3), n_temperatures=16, n_ladders=8, nonfinite="raise", seed=0)
state = sampler.initialize()
state, _ = sampler.warmup(state, n_sweeps=1024, adapt_schedule=True, adapt_local=True)
res = sampler.sample(state, n_sweeps=2048)
d = res.diagnostics

print("n_sweeps", d["n_sweeps"])
print("edge_rejection", [round(v, 2) for v in d["edge_rejection"].tolist()])
print("barrier_estimate", round(d["barrier_estimate"], 2))
print("round_trip_rate", round(d["round_trip_rate"], 4),
      "predicted", round(d["predicted_round_trip_rate"], 4))
print("round_trips_per_ladder", d["round_trips_per_ladder"].tolist())
print("nonfinite", d["nonfinite_local"], d["nonfinite_exchange"], d["nonfinite_reference"])

x0 = res.samples[..., 0].cpu()                         # (S, B): one scalar, B independent ladders
print("rhat", round(dg.rhat(x0), 3), "ess_bulk", round(dg.ess_bulk(x0)),
      "ess_tail", round(dg.ess_tail(x0)), "ess_mean", round(dg.ess_mean(x0)))
summ = dg.summarize(res.samples, names=["a", "b"])
print({k: round(v["rhat"], 3) for k, v in summ.items()})
