"""A Pyro mixture model with label switching, sampled with NRPT (docs/guide/pyro.md).
Needs `pip install "nrptorch[pyro]"`."""
import pyro
import pyro.distributions as dist
import torch

from nrptorch.pyro import NRPTPyro

F64 = torch.float64


def model(y):
    # exchangeable prior and likelihood: the posterior is symmetric under swapping the labels,
    # so exactly half of its mass has mu[0] > mu[1]
    mu = pyro.sample("mu", dist.Normal(torch.zeros(2, dtype=F64), 10.0).to_event(1))
    mix = dist.MixtureSameFamily(dist.Categorical(torch.full((2,), 0.5, dtype=F64)), dist.Normal(mu, 1.0))
    with pyro.plate("data", len(y)):
        pyro.sample("obs", mix, obs=y)


g = torch.Generator().manual_seed(0)
y = torch.where(torch.rand(200, generator=g, dtype=F64) < 0.5, -2.5, 2.5) + torch.randn(200, generator=g, dtype=F64)

res = NRPTPyro(model, (y,), n_temperatures=16, n_ladders=8, seed=0).run(warmup=1000, n_sweeps=2000)
mu = res.samples["mu"]  # (draws, ladders, 2), constrained space
frac = (mu[..., 0] > mu[..., 1]).double().mean(0)  # per ladder
print("P(mu[0] > mu[1]) per ladder:", frac.numpy().round(2), "(exact 0.5)")
print("R-hat / ESS:", res.site_summary["mu"])
print("log marginal likelihood:", round(res.log_evidence, 2), "+-", round(res.evidence.mcse, 2))
