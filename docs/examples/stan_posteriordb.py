"""A posteriordb model with NRPT (docs/guide/stan.md). Needs `pip install "nrptorch[stan]"`,
a C++ toolchain, and NRPTORCH_POSTERIORDB=<posteriordb>/posterior_database."""
import torch

from nrptorch import NRPT, MultivariateNormalReference, RandomWalkMH, AdaptationConfig
from nrptorch.stan import from_posteriordb, stan_path

density, reference = from_posteriordb("eight_schools-eight_schools_noncentered")
D = density.dim  # unconstrained dimension

# Stan programs do not separate prior and likelihood: the path runs from a reference of our
# choice to the posterior. Here a broad Gaussian; its width decides which modes the hot
# temperatures can reach.
ref = MultivariateNormalReference(torch.zeros(D, dtype=torch.float64), 9.0 * torch.eye(D, dtype=torch.float64))
smp = NRPT(stan_path(density, ref), RandomWalkMH(RandomWalkMH.default_step(D)), n_temperatures=16,
           n_ladders=8, dtype=torch.float64, seed=0)
st, _ = smp.warmup(smp.initialize(), 1024, adaptation=AdaptationConfig())
res = smp.sample(st, 2000)

u = res.samples.reshape(-1, D)
theta = density.to_names(u, reference["comparable"])  # (N, len(comparable)) in Stan's names
print("names:", reference["comparable"][:3], "...")
print("posterior means (NRPT):     ", theta.mean(0)[:3].round(2))
print("posterior means (reference):", reference["draws"].reshape(-1, len(reference["names"]))
      [:, [reference["names"].index(n) for n in reference["comparable"][:3]]].mean(0).round(2))
print("log marginal likelihood:", round(res.evidence.log_z, 3), "+-", round(res.evidence.mcse, 3))
density.close()
