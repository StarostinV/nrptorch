"""Reference distributions."""

import pytest
import torch

from nrptorch import MultivariateNormalReference

F64 = torch.float64


def test_multivariate_normal_reference():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(3, 3, generator=g, dtype=F64)
    cov = A @ A.T + 0.5 * torch.eye(3, dtype=F64)
    loc = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
    q = MultivariateNormalReference(loc, cov)
    x = torch.randn(50, 3, generator=g, dtype=F64)
    torch.testing.assert_close(q.log_prob(x), torch.distributions.MultivariateNormal(loc, cov).log_prob(x))
    s = q.sample(200000, generator=torch.Generator().manual_seed(1), device="cpu", dtype=F64)
    torch.testing.assert_close(s.mean(0), loc, atol=0.02, rtol=0)
    torch.testing.assert_close(torch.cov(s.T), cov, atol=0.05, rtol=0.02)


@pytest.mark.parametrize("loc,cov", [([float("nan")], [[1.0]]), ([0.0], [[float("inf")]]),
                                     ([0.0, 0.0], [[1e-12, 9e-9], [0.0, 1e-12]]), ([0.0], [[-1.0]]),
                                     ([0.0, 0.0], [[1e-6, 5e-9], [0.0, 1e-6]])])  # PD once symmetrized
def test_invalid_gaussian_reference_is_refused(loc, cov):
    with pytest.raises((ValueError, RuntimeError)):  # torch raises LinAlgError (a RuntimeError) for non-PD
        MultivariateNormalReference(torch.tensor(loc, dtype=F64), torch.tensor(cov, dtype=F64))


def test_unrepresentable_factor_is_refused_on_use():
    q = MultivariateNormalReference(torch.zeros(1, dtype=F64), torch.tensor([[1e-100]], dtype=F64))
    q.log_prob(torch.zeros(1, 1, dtype=F64))  # fine in float64
    with pytest.raises(ValueError, match="not representable"):
        q.log_prob(torch.zeros(1, 1, dtype=torch.float32))


def test_large_valid_covariance_and_unrepresentable_mean():
    q = MultivariateNormalReference(torch.zeros(1, dtype=F64), torch.tensor([[1e308]], dtype=F64))
    assert torch.isfinite(q.chol).all() and float(q.chol[0, 0]) == pytest.approx(1e154)
    q.log_prob(torch.zeros(1, 1, dtype=F64))
    far = MultivariateNormalReference(torch.tensor([1e100], dtype=F64), torch.eye(1, dtype=F64))
    far.log_prob(torch.zeros(1, 1, dtype=F64))
    with pytest.raises(ValueError, match="mean is not representable"):
        far.sample(2, generator=torch.Generator(), device="cpu", dtype=torch.float32)


def test_subnormal_covariance_is_kept():
    q = MultivariateNormalReference(torch.zeros(1, dtype=F64), torch.tensor([[5e-324]], dtype=F64))
    assert float(q.chol[0, 0]) > 0
