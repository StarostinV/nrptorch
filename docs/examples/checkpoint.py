"""Checkpoint and exact resume."""
import os
import tempfile
import torch
from nrptorch import NRPT, GeometricPath, RandomWalkMH, DiagNormalReference

D = 2
prior = DiagNormalReference(torch.zeros(D), 3.0 * torch.ones(D))


def log_likelihood(x):
    return -0.5 * ((x - 1.0) ** 2).sum(-1) / 0.5**2


path = GeometricPath(prior.log_prob, prior.sample, log_likelihood=log_likelihood)


def make():
    return NRPT(path, RandomWalkMH(0.3), n_temperatures=8, n_ladders=4, seed=3)


# reference: one uninterrupted run
a = make()
sa = a.initialize()
full = a.sample(sa, n_sweeps=200, thin=4).samples

# split run with a checkpoint written to disk in the middle
b = make()
sb = b.initialize()
r1 = b.sample(sb, n_sweeps=100, thin=4)
ckpt_file = os.path.join(tempfile.mkdtemp(), "ckpt.pt")
torch.save(b.checkpoint(r1.state), ckpt_file)

c = make()                                    # a fresh sampler with the same settings
sc = c.restore(torch.load(ckpt_file, weights_only=True))
r2 = c.sample(sc, n_sweeps=100, thin=4)
resumed = torch.cat([r1.samples, r2.samples])
print("identical to uninterrupted run:", bool(torch.equal(full, resumed)))
