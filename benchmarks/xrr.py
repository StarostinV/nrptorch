"""XRR target for nrptorch (docs/XRR_BENCHMARK_DESIGN.md, approved 3 Dec 2026).

Posterior over the 3K+1 structural unit-cube coordinates of a K-slab organic
film (layercount prior "distinct_npe"), one curve per group, sampled in
z = logit(u). Needs the layercount checkout and its venv (panpe-dev on the path):

    PYTHONPATH=<nrptorch>/src  <layercount>/.venv/bin/python ...

Reference q(z): the prior pushed to z, i.e. independent standard logistic
coordinates restricted to adjacent SLD contrast >= D_RHO_MIN (log q = -inf
otherwise), normalized by the acceptance probability c_K (log c_K is a constant
and does not affect sampling). Exact draws by rejection on the SLD block, the
same rule as layercount params.sample_unit.

Precision: everything except the Abeles kernel runs in float64 (sigmoid, the
stick-breaking / roughness transform, contrast check, residuals): in float32,
sigmoid saturates to exactly 1 for z >~ 17 and the fractional-power stick
transform turns that into log-likelihood errors of ~100 (codex review, 3 Dec).
Only the reflectivity kernel runs in the problem dtype (float32 by default):
measured vs full float64 (benchmarks/test_xrr.py; empirical, not a bound): |d log L| <= 0.041
at sampled states within 50 log units of the curve's best and up to ~0.5 far below it
(K = 1, 2, 4, incl. |z| <= 30; codex probes: 0.014 near the best, 0.51 worst).
This deviates from the design's float64 likelihood for a 15x speed-up on the RTX 3060.

Likelihood (layercount DESIGN section 2, s known per curve):
    log p(y | u) = -sum_i (ln y_i - ln R(q_i; u))^2 / (2 s^2) - N ln s - (N/2) ln 2 pi
(the - sum ln y_i term is constant in u and dropped).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

LAYERCOUNT = Path(os.environ.get("LAYERCOUNT", Path(__file__).resolve().parents[2] / "layercount"))
sys.path.insert(0, str(LAYERCOUNT))

import fit_gpu as FG  # noqa: E402
import params as P  # noqa: E402
import sim as S  # noqa: E402

PRIOR = "distinct_npe"
P.set_prior(PRIOR)


def n_struct(K: int) -> int:
    return 3 * K + 1


class XRRProblem:
    """G curves sharing one grid q (N,), each with its own y (N,) and noise s."""

    def __init__(self, K: int, q, y, s, device="cuda", dtype=torch.float32):
        self.K = K
        self.NS = n_struct(K)
        self.DIM = P.dim(K)
        self.device, self.dtype = torch.device(device), dtype
        self.q = torch.as_tensor(np.asarray(q), dtype=dtype, device=device)
        self.y = torch.as_tensor(np.asarray(y), dtype=dtype, device=device)
        self.s = torch.as_tensor(np.asarray(s), dtype=dtype, device=device)
        if self.q.dim() != 1 or self.y.shape != (self.s.numel(), self.q.numel()):
            raise ValueError("need q (N,), y (G, N), s (G,)")
        if not (self.y > 0).all():
            raise ValueError("reflectivities must be positive")
        self.G, self.N = self.y.shape
        self.log_y = torch.log(torch.as_tensor(np.asarray(y), dtype=torch.float64, device=device))
        rho_lo, rho_hi = P.RHO_RANGE
        self._rho = (rho_lo, rho_hi - rho_lo)
        s64 = torch.as_tensor(np.asarray(s), dtype=torch.float64, device=device)
        self.s64 = s64
        self._log_norm = -self.N * torch.log(s64) - 0.5 * self.N * math.log(2 * math.pi)

    # ---------------------------------------------------------------- prior
    def _contrast_ok(self, u_rho: torch.Tensor) -> torch.Tensor:
        if self.K == 1:
            return torch.ones(u_rho.shape[0], dtype=torch.bool, device=u_rho.device)
        rho = self._rho[0] + self._rho[1] * u_rho
        return (torch.diff(rho, dim=1).abs() >= P.D_RHO_MIN).all(1)

    def log_reference(self, z: torch.Tensor) -> torch.Tensor:
        z64 = z.double()
        # standard logistic log density, stable: -z - 2 softplus(-z)
        lp = (-z64 - 2 * torch.nn.functional.softplus(-z64)).sum(-1)
        u_rho = torch.sigmoid(z64[:, self.K:2 * self.K])
        lp = torch.where(self._contrast_ok(u_rho), lp, torch.full_like(lp, float("-inf")))
        return lp.to(z.dtype)

    def sample_reference(self, n: int, *, generator, device, dtype) -> torch.Tensor:
        """Exact draws: uniform cube, SLD block redrawn until the contrast holds
        (as params.sample_unit), mapped to z = logit(u). One host sync per redraw round."""
        u = torch.rand(n, self.NS, generator=generator, device=device, dtype=torch.float64)
        sl = slice(self.K, 2 * self.K)
        bad = ~self._contrast_ok(u[:, sl])
        for _ in range(10_000):
            idx = bad.nonzero().squeeze(1)
            if idx.numel() == 0:
                break
            fresh = torch.rand(idx.numel(), self.K, generator=generator, device=device, dtype=torch.float64)
            u[idx, sl] = fresh
            bad[idx] = ~self._contrast_ok(fresh)
        else:
            raise RuntimeError("contrast rejection did not terminate")
        # finite-precision note: u is clamped to [1e-12, 1 - 1e-12] (|z| <= 27.6), and the
        # contrast is checked in float64 before the cast to dtype; a draw within one float32
        # ulp of the contrast boundary can flip (not observed in 2e6 draws, codex review).
        u = u.clamp(1e-12, 1 - 1e-12)
        return torch.logit(u).to(dtype)

    # ----------------------------------------------------------- likelihood
    def curves(self, z: torch.Tensor, kernel_dtype=None) -> torch.Tensor:
        """(N_rows, NS) -> model reflectivity (N_rows, N) on the shared grid.
        Transform in float64; Abeles kernel in kernel_dtype (default: the problem dtype)."""
        kd = kernel_dtype or self.dtype
        u = torch.sigmoid(z.double())
        full = torch.cat([u, torch.full((u.shape[0], self.DIM - self.NS), 0.5,
                                        dtype=u.dtype, device=u.device)], 1)
        p = {k: v.to(kd) for k, v in FG.transform_t(full, self.K).items()}
        return FG.model_t(self.q.to(kd).expand(u.shape[0], -1), p)

    def chi2(self, z: torch.Tensor, group: torch.Tensor, kernel_dtype=None) -> torch.Tensor:
        """sum_i ((ln y_i - ln R_i) / s)^2 in float64 (layercount's chi2 convention)."""
        R = self.curves(z, kernel_dtype).double()
        r = (self.log_y[group] - torch.log(R)) / self.s64[group, None]
        return (r * r).sum(-1)

    def log_likelihood(self, z: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        ll = -0.5 * self.chi2(z, group) + self._log_norm.double()[group]
        return ll.to(z.dtype)

    def path(self):
        from nrptorch import GeometricPath
        return GeometricPath(self.log_reference, self.sample_reference,
                             log_likelihood=self.log_likelihood, grouped=True)


def simulate_curves(K: int, n: int, seed: int):
    """i.i.d. curves from the distinct_npe prior at fixed K (layercount's simulator).
    Returns dict(q (N,), y (n,N), s (n,), z_true (n, NS))."""
    rng = np.random.default_rng(seed)
    b = S.simulate(n, rng, device="cpu", K=np.full(n, K), return_units=True)
    q = b["q"].numpy()
    if not np.allclose(q, q[0]) or not b["mask"].all():
        raise RuntimeError("expected one fixed, fully observed grid under distinct_npe")
    u = b["units"][:, :n_struct(K)]
    z = np.log(np.clip(u, 1e-12, 1)) - np.log1p(-np.clip(u, 0, 1 - 1e-12))
    return dict(q=q[0], y=b["y"].numpy().astype(np.float64), s=b["s"].numpy().astype(np.float64),
                z_true=z)


def load_npe_testset(n: int, offset: int = 0):
    """First n curves of layercount's i.i.d. K = 4 test set (seed 1919, unselected)."""
    te = np.load(LAYERCOUNT / "runs" / "npe_test" / "eval" / "test.npz")
    sl = slice(offset, offset + n)
    if not (te["K"][sl] == 4).all() or not te["mask"][sl].all():
        raise RuntimeError("unexpected test set content")
    q = te["q"][sl]
    if not np.allclose(q, q[0]):
        raise RuntimeError("expected one fixed grid")
    u = te["units"][sl, :n_struct(4)]
    z = np.log(np.clip(u, 1e-12, 1)) - np.log1p(-np.clip(u, 0, 1 - 1e-12))
    return dict(q=q[0], y=te["y"][sl].astype(np.float64), s=te["s"][sl].astype(np.float64), z_true=z)
