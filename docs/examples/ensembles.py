"""Ensemble explorers, kernel mixtures and the untempered baseline (docs/guide/explorers.md)."""
import torch

import nrptorch
from nrptorch import (DEMove, DiagNormalReference, GeometricPath, Mixture, RandomWalkMH, StretchMove,
                      Untempered)

D = 4
prior = torch.distributions.Normal(torch.zeros(D), 3.0)
centers = torch.stack([torch.full((D,), -2.0), torch.full((D,), 2.0)])


def log_likelihood(x):  # two separated bumps
    return torch.logsumexp(-0.5 * ((x[:, None, :] - centers.to(x)) ** 2).sum(-1) / 0.4 ** 2, 1)


# 1. NRPT with the stretch move by name: ensembles of 2D = 8 ladders, 4 ensembles by default
res = nrptorch.sample(log_likelihood, prior, explorer="stretch", n_samples=1000, warmup=512,
                      n_temperatures=16, seed=0, warn=False)
print("stretch:", res.samples.shape, "independent units", res.units.shape[1])

# 2. A mixture of moves, each with its own tuning: DE with a fixed scale 1 (mode jumps) on 10%
#    of the calls, adaptively tuned DE otherwise
mix = Mixture([(DEMove(gamma0=1.0, adapt=False), 0.1), (DEMove(), 0.9)])
res = nrptorch.sample(log_likelihood, prior, explorer=mix, ensemble_size=8, n_samples=1000,
                      warmup=512, n_temperatures=16, seed=0, warn=False)
print("DE mixture: P(right mode) =", float((res.samples[..., 0] > 0).float().mean()))

# 3. The same likelihood without tempering, for comparison at equal cost
ref = DiagNormalReference(torch.zeros(D), torch.full((D,), 3.0))
path = GeometricPath(ref.log_prob, ref.sample, log_likelihood=log_likelihood)
unt = Untempered(path, RandomWalkMH(RandomWalkMH.default_step(D)), n_chains=128, seed=0)
st, _ = unt.warmup(unt.initialize(), 512, adapt_local=True)
out = unt.sample(st, 1000)
print("untempered RWM:", out.samples.shape)  # (S, chains, D)
