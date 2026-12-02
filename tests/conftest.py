import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

from nrptorch import DiagNormalReference, GeometricPath  # noqa: E402


class GaussianModel:
    """Prior N(0, I_D), likelihood prod_d N(y_d; x_d, sigma^2).

    Tempered law pi_beta: independent normals with precision 1 + beta/sigma^2
    and mean (beta/sigma^2) y / precision. The normalized likelihood makes the
    evidence analytic as well.
    """

    def __init__(self, D=2, sigma=0.5, y=None):
        self.D, self.sigma = D, sigma
        self.y = torch.as_tensor(y if y is not None else [1.0 + 0.5 * d for d in range(D)],
                                 dtype=torch.float64)
        self.prior = DiagNormalReference(torch.zeros(D, dtype=torch.float64),
                                         torch.ones(D, dtype=torch.float64))

    def log_likelihood(self, x):
        y = self.y.to(x)
        return (-0.5 * ((x - y) / self.sigma) ** 2 - math.log(self.sigma)
                - 0.5 * math.log(2 * math.pi)).sum(-1)

    def path(self):
        return GeometricPath(self.prior.log_prob, self.prior.sample, log_likelihood=self.log_likelihood)

    def tempered_moments(self, beta):
        prec = 1.0 + beta / self.sigma ** 2
        return (beta / self.sigma ** 2) * self.y / prec, torch.full((self.D,), 1.0 / prec,
                                                                    dtype=torch.float64)

    def exact_draws(self, betas, B, gen):
        K = len(betas)
        out = torch.empty(B, K, self.D, dtype=torch.float64)
        for k, beta in enumerate(betas):
            m, v = self.tempered_moments(float(beta))
            out[:, k] = m + v.sqrt() * torch.randn(B, self.D, generator=gen, dtype=torch.float64)
        return out


@pytest.fixture
def gauss():
    return GaussianModel()
