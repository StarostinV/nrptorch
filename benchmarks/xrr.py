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

Precision (default since 3 Dec 2026): the whole likelihood, including the reflectivity
kernel, runs in float64 (kernel_dtype=torch.float64), whatever the sampler dtype. The
float32-kernel option below is kept for comparison. History: everything except the kernel
runs in float64 (sigmoid, the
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


def parratt_t(q: torch.Tensor, d: torch.Tensor, sigma: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Batched Parratt recursion with Nevot-Croce factors (torch port of layercount
    ns_ref.parratt_f64, which is pinned to panpe's abeles in float64).

    q (B,N) momentum transfer; d (B,L) layer thicknesses (top layer first, substrate
    excluded); sigma (B,L+1) interface roughnesses; rho (B,L+1) SLDs (1e-6 A^-2) of the
    layers and the substrate; ambient SLD 0. Elementwise complex arithmetic only, no
    2x2 matrix products. Returns |r|^2 clamped to 1, (B,N), in q's real dtype.

    Critical edge: a layer with kz^2 = 0 exactly (q at its critical edge; reachable in
    float32 for valid priors, codex review) makes the recursion 0/0 (r = +1 then -1 with unit
    phase). Exactly-zero kz^2 (and only those) gets kz^2 = i * 1e-12 (q/2)^2, i.e. |kz| ~
    1e-6 q/2 and |r| ~ 1 - 2e-6, which float32 resolves; R is continuous there, so this is
    the limit to ~1e-6. Nonzero kz^2 are untouched (equality with panpe abeles: 1e-9, float64).
    """
    cdt = torch.complex128 if q.dtype == torch.float64 else torch.complex64
    B, L = d.shape
    rho_all = torch.cat([torch.zeros(B, 1, dtype=rho.dtype, device=rho.device), rho], 1) * 1e-6
    k0sq = ((q / 2) ** 2)[:, :, None]
    kz2 = k0sq.to(cdt) - (4 * math.pi * rho_all)[:, None, :].to(cdt)
    kz2 = torch.where(kz2 == 0, (1j * 1e-12 * k0sq).to(cdt), kz2)
    kz = torch.sqrt(kz2)
    k1, k2 = kz[..., :-1], kz[..., 1:]  # (B,N,L+1)
    r = (k1 - k2) / (k1 + k2) * torch.exp(-2 * k1 * k2 * (sigma ** 2)[:, None, :].to(cdt))
    ph = torch.exp(2j * kz[..., 1:-1] * d[:, None, :].to(cdt))  # (B,N,L)
    X = r[..., -1]
    for j in range(L - 1, -1, -1):
        Xp = X * ph[..., j]
        X = (r[..., j] + Xp) / (1 + r[..., j] * Xp)
    return torch.clamp(X.abs() ** 2, max=1.0).to(q.dtype)


def model_curve(q: torch.Tensor, p: dict) -> torch.Tensor:
    """R~ = r_s * R(q + q_off) + 10^logb on per-row q (B,N): layercount fit_gpu.model_t with
    the Parratt kernel instead of panpe's 2x2-matrix Abeles."""
    B = q.shape[0]
    dt, dev = q.dtype, q.device
    th = torch.cat([p["d"], torch.full((B, 1), P.D_OX, dtype=dt, device=dev)], 1)
    ro = torch.cat([p["sigma"], torch.full((B, 1), P.SIGMA_SI, dtype=dt, device=dev)], 1)
    sl = torch.cat([p["rho"], torch.full((B, 1), P.RHO_OX, dtype=dt, device=dev),
                    torch.full((B, 1), P.RHO_SI, dtype=dt, device=dev)], 1)
    qq = torch.clamp(q + p["qoff"][:, None], min=0.0)
    return p["rs"][:, None] * parratt_t(qq, th, ro, sl) + 10.0 ** p["logb"][:, None]


class XRRProblem:
    """G curves sharing one grid q (N,), each with its own y (N,) and noise s."""

    def __init__(self, K: int, q, y, s, device="cuda", dtype=torch.float32, kernel="parratt",
                 kernel_dtype=torch.float64, chunk=8192, sld_param="cube"):
        """sld_param: 'cube' = z = logit(u) of layercount's unit cube, with log q = -inf where
        the adjacent-SLD contrast constraint fails (a hard wall); 'gap' = the gap-skipping
        bijection (see gap_forward), which maps an unconstrained z onto the feasible set
        exactly, with no zero-density region (agreed with the user, 3 Dec 2026)."""
        if kernel not in ("parratt", "abeles"):
            raise ValueError("kernel must be 'parratt' or 'abeles' (panpe)")
        if sld_param not in ("cube", "gap"):
            raise ValueError("sld_param must be 'cube' or 'gap'")
        self.sld_param = sld_param
        self.kernel = kernel
        self.K = K
        self.NS = n_struct(K)
        self.DIM = P.dim(K)
        self.device, self.dtype = torch.device(device), dtype
        # the reflectivity kernel runs in float64 by default (decided 3 Dec 2026: float64 Parratt
        # is 2-3x faster than panpe's float32 Abeles on the RTX 3060 and removes the float32
        # critical-edge and far-tail errors); rows are evaluated in chunks to bound memory
        self.kernel_dtype = kernel_dtype
        self.chunk = chunk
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
    def gap_forward(self, w: torch.Tensor):
        """Gap-skipping bijection for the SLD block, float64.

        w (N,K) in (0,1): w_1 = (rho_1 - lo)/span; for k >= 1, given rho_k the feasible values
        of rho_{k+1} are [lo, rho_k - D] U [rho_k + D, hi], of lengths a = max(0, rho_k - D - lo)
        and b = max(0, hi - rho_k - D), L_k = a + b (>= span - 2D > 0); with x = w_{k+1} L_k,
            rho_{k+1} = lo + x            if x < a
            rho_{k+1} = rho_k + D + x - a otherwise.
        The uniform prior on the feasible set has density prod_k L_k(rho_k) / Z in w
        (the Jacobian of the map; Z = c_K span^(K-1) is a constant). Returns
        (rho (N,K), sum_k log L_k (N,)).

        Boundary convention: half-open. Forward maps x = a to the upper piece's start
        rho_k + D (unless that piece is empty); the lower piece's endpoint rho_k - D is reached
        only in that empty-upper case. The inverse (v < r -> lower) therefore maps both
        rho_k - D and rho_k + D to w = a / L: a bijection almost everywhere, which is all the
        continuous prior needs (measure-zero boundary)."""
        lo, span = self._rho
        hi, Dl = lo + span, P.D_RHO_MIN
        rho = [lo + span * w[:, 0]]
        logL = torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
        for k in range(1, self.K):
            r = rho[-1]
            a = (r - Dl - lo).clamp(min=0)
            b = (hi - r - Dl).clamp(min=0)
            L = a + b
            x = w[:, k] * L
            # lower piece if x < a, or always when the upper piece is empty (b = 0): with w
            # saturated to 1, x = a would otherwise select the empty upper piece (codex review)
            lower = (x < a) | (b <= 0)
            rho.append(torch.where(lower, lo + x, r + Dl + (x - a)))
            logL = logL + torch.log(L)
        return torch.stack(rho, 1), logL

    def gap_inverse(self, rho: torch.Tensor) -> torch.Tensor:
        """Inverse of gap_forward on the feasible set (float64): rho (N,K) -> w (N,K)."""
        lo, span = self._rho
        hi, Dl = lo + span, P.D_RHO_MIN
        w = [(rho[:, 0] - lo) / span]
        for k in range(1, self.K):
            r, v = rho[:, k - 1], rho[:, k]
            a = (r - Dl - lo).clamp(min=0)
            b = (hi - r - Dl).clamp(min=0)
            x = torch.where(v < r, v - lo, a + (v - r - Dl))
            w.append(x / (a + b))
        return torch.stack(w, 1)

    def z_to_u(self, z: torch.Tensor) -> torch.Tensor:
        """Sampler coordinates -> layercount unit cube u (float64)."""
        u = torch.sigmoid(z.double())
        if self.sld_param == "gap":
            sl = slice(self.K, 2 * self.K)
            rho, _ = self.gap_forward(u[:, sl])
            u = u.clone()
            u[:, sl] = (rho - self._rho[0]) / self._rho[1]
        return u

    def u_to_z(self, u: torch.Tensor) -> torch.Tensor:
        """layercount unit cube u (feasible) -> sampler coordinates (float64)."""
        u = u.double().clone()
        if self.sld_param == "gap":
            sl = slice(self.K, 2 * self.K)
            u[:, sl] = self.gap_inverse(self._rho[0] + self._rho[1] * u[:, sl])
        u = u.clamp(1e-12, 1 - 1e-12)
        return torch.logit(u)

    def _contrast_ok(self, u_rho: torch.Tensor) -> torch.Tensor:
        if self.K == 1:
            return torch.ones(u_rho.shape[0], dtype=torch.bool, device=u_rho.device)
        rho = self._rho[0] + self._rho[1] * u_rho
        return (torch.diff(rho, dim=1).abs() >= P.D_RHO_MIN).all(1)

    def log_reference(self, z: torch.Tensor) -> torch.Tensor:
        """log prior density in sampler coordinates, up to the constant -log Z (cube: Z = c_K;
        gap: Z = c_K span^(K-1)), which does not affect sampling."""
        z64 = z.double()
        # standard logistic log density, stable: -z - 2 softplus(-z)
        lp = (-z64 - 2 * torch.nn.functional.softplus(-z64)).sum(-1)
        u_rho = torch.sigmoid(z64[:, self.K:2 * self.K])
        if self.sld_param == "gap":
            lp = lp + self.gap_forward(u_rho)[1]  # Jacobian of the gap map; no infeasible region
        else:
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
        return self.u_to_z(u).to(dtype)

    # ----------------------------------------------------------- likelihood
    def curves(self, z: torch.Tensor, kernel_dtype=None) -> torch.Tensor:
        """(N_rows, NS) -> model reflectivity (N_rows, N) on the shared grid.
        Transform in float64; reflectivity kernel in kernel_dtype (default self.kernel_dtype)."""
        kd = kernel_dtype or self.kernel_dtype
        if z.shape[0] > self.chunk:
            return torch.cat([self.curves(c, kd) for c in z.split(self.chunk)])
        u = self.z_to_u(z)
        full = torch.cat([u, torch.full((u.shape[0], self.DIM - self.NS), 0.5,
                                        dtype=u.dtype, device=u.device)], 1)
        p = {k: v.to(kd) for k, v in FG.transform_t(full, self.K).items()}
        model = model_curve if self.kernel == "parratt" else FG.model_t
        return model(self.q.to(kd).expand(u.shape[0], -1), p)

    def chi2(self, z: torch.Tensor, group: torch.Tensor, kernel_dtype=None) -> torch.Tensor:
        """sum_i ((ln y_i - ln R_i) / s)^2 in float64 (layercount's chi2 convention)."""
        R = self.curves(z, kernel_dtype).double()
        r = (self.log_y[group] - torch.log(R)) / self.s64[group, None]
        return (r * r).sum(-1)

    def log_likelihood(self, z: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        ll = -0.5 * self.chi2(z, group) + self._log_norm.double()[group]
        return ll.to(z.dtype)

    def path(self, grad_chunk: int | None = 2048):
        from nrptorch import GeometricPath
        return GeometricPath(self.log_reference, self.sample_reference,
                             log_likelihood=self.log_likelihood, grouped=True, grad_chunk=grad_chunk)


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
