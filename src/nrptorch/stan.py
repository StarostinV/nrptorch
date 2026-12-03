"""Stan models as nrptorch densities, via BridgeStan; posteriordb loading.

Optional dependencies: ``bridgestan`` (and a C++ toolchain to compile models), ``posteriordb``
for ``from_posteriordb``. The core library never imports this module.

Space: BridgeStan's unconstrained parameter space, log density with the change-of-variables
Jacobian (``jacobian=True``) and normalizing constants (``propto=False``). This is exactly
nrptorch's convention (densities on R^D, constraints by reparametrization). Stan programs do
not separate prior and likelihood, so a path is built with ``log_target`` and a reference
chosen by the caller (``stan_path``).

Evaluation is on the CPU in float64 (Stan's own arithmetic), one row at a time inside
BridgeStan, spread over a thread pool (the ctypes calls release the GIL). Gradients use Stan's
reverse-mode autodiff stack, which is thread-safe only in models compiled with
STAN_THREADS=true: concurrent gradient calls on a default build segfault as soon as Stan throws
an error (verified 3 Dec 2026). ``from_posteriordb`` compiles with STAN_THREADS; for other
models ``StanDensity`` reads the build flag and evaluates gradients serially when it is off. Inputs on another
device/dtype are copied to CPU float64 and results copied back, so a Stan density can be used
by samplers running on the GPU, at the cost of the transfers.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from .paths import GeometricPath


class _StanLogDensity(torch.autograd.Function):
    """Value in forward; when the input requires grad, the gradient is computed in the same
    BridgeStan call and reused in backward (no second evaluation)."""

    @staticmethod
    def forward(ctx, x, density):
        need = x.requires_grad
        lp, grad = density._eval(x.detach(), need)
        if need:
            ctx.save_for_backward(grad)
        return lp

    @staticmethod
    def backward(ctx, g_out):
        (grad,) = ctx.saved_tensors
        return g_out[:, None] * grad, None


class StanDensity:
    """Batched log density of a BridgeStan model: ``density(x)`` maps (N, D) -> (N,).

    ``model``: a ``bridgestan.StanModel``. ``n_threads``: worker threads (default: all cores,
    capped by N). Nonfinite values (outside the support, numerical failures) are returned as
    -inf, and their gradients as zero (BridgeStan raises on such points; the sampler then
    rejects the proposal)."""

    def __init__(self, model, n_threads: Optional[int] = None):
        self.model = model
        self.dim = model.param_unc_num()
        self.n_threads = n_threads or os.cpu_count() or 1
        self._pool = ThreadPoolExecutor(self.n_threads) if self.n_threads > 1 else None
        # gradients on several threads need a STAN_THREADS build (thread-local autodiff stack)
        self.threaded_gradients = "STAN_THREADS=true" in model.model_info()

    def _rows(self, x: np.ndarray, need_grad: bool):
        m = self.model
        N = x.shape[0]
        lp = np.empty(N)
        grad = np.zeros((N, self.dim)) if need_grad else None

        def work(lo, hi):
            for i in range(lo, hi):
                try:
                    if need_grad:
                        v, g = m.log_density_gradient(x[i], propto=False, jacobian=True)
                        if np.isfinite(v) and np.all(np.isfinite(g)):
                            lp[i], grad[i] = v, g
                        else:
                            lp[i] = -np.inf
                    else:
                        v = m.log_density(x[i], propto=False, jacobian=True)
                        lp[i] = v if np.isfinite(v) else -np.inf
                except RuntimeError:  # BridgeStan raises outside the support / on Stan errors
                    lp[i] = -np.inf

        if self._pool is None or N < 2 * self.n_threads or (need_grad and not self.threaded_gradients):
            work(0, N)
        else:
            bounds = np.linspace(0, N, self.n_threads + 1).astype(int)
            list(self._pool.map(lambda ab: work(*ab), zip(bounds[:-1], bounds[1:])))
        return lp, grad

    def _eval(self, x: Tensor, need_grad: bool):
        if x.dim() != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected (N, {self.dim}), got {tuple(x.shape)}")
        xn = np.ascontiguousarray(x.detach().to("cpu", torch.float64).numpy())
        lp, grad = self._rows(xn, need_grad)
        out = torch.from_numpy(lp).to(device=x.device, dtype=x.dtype)
        g = torch.from_numpy(grad).to(device=x.device, dtype=x.dtype) if need_grad else None
        return out, g

    def __call__(self, x: Tensor) -> Tensor:
        if x.requires_grad:
            return _StanLogDensity.apply(x, self)
        return self._eval(x, False)[0]

    # ------------------------------------------------------------ transforms
    def param_names(self, include_tp: bool = False) -> list[str]:
        """Constrained parameter names, optionally followed by transformed parameters, Stan
        style ``theta[1]`` (BridgeStan's ``theta.1`` converted). Generated quantities are not
        supported (they need Stan's RNG)."""
        return [_bs_to_stan_name(n) for n in self.model.param_names(include_tp=include_tp, include_gq=False)]

    def constrain(self, u: Tensor, include_tp: bool = False) -> np.ndarray:
        """(N, D) unconstrained -> (N, P) constrained parameters (and transformed parameters
        with ``include_tp``), ordered as ``param_names(include_tp)``."""
        un = np.ascontiguousarray(u.detach().to("cpu", torch.float64))
        return np.stack([self.model.param_constrain(np.ascontiguousarray(row), include_tp=include_tp, include_gq=False)
                         for row in un])

    def to_names(self, u: Tensor, names: list[str]) -> np.ndarray:
        """(N, D) unconstrained draws -> (N, len(names)) values of the named parameters or
        transformed parameters, e.g. the quantities a posteriordb reference posterior covers."""
        allnames = self.param_names(include_tp=True)
        idx = {n: i for i, n in enumerate(allnames)}
        missing = [n for n in names if n not in idx]
        if missing:
            raise KeyError(f"not parameters or transformed parameters of the model: {missing[:5]}")
        return self.constrain(u, include_tp=True)[:, [idx[n] for n in names]]

    def unconstrain(self, theta: np.ndarray) -> Tensor:
        """(N, P) constrained parameters (``param_names()`` order) -> (N, D) unconstrained."""
        theta = np.ascontiguousarray(theta, dtype=np.float64)  # BridgeStan needs C-contiguous rows
        return torch.from_numpy(np.stack([self.model.param_unconstrain(np.ascontiguousarray(row)) for row in theta]))


def _bs_to_stan_name(n: str) -> str:
    """BridgeStan 'theta.1.2' -> Stan 'theta[1,2]'."""
    head, *idx = n.split(".")
    return f"{head}[{','.join(idx)}]" if idx else head


def stan_path(density: StanDensity, reference, grad_chunk: Optional[int] = None) -> GeometricPath:
    """Path from ``reference`` (an object with ``log_prob`` and ``sample(n, *, generator,
    device, dtype)``, e.g. ``DiagNormalReference`` or ``MultivariateNormalReference``) to the
    Stan posterior. The reference must have full support on R^D; how wide it is decides which
    modes the hot temperatures can reach."""
    return GeometricPath(reference.log_prob, reference.sample, log_target=density, grad_chunk=grad_chunk)


def compile_threaded(stan_file: str, cache_dir: Optional[str] = None) -> str:
    """Compile a copy of ``stan_file`` with STAN_THREADS=true into ``cache_dir`` (default
    $NRPTORCH_STAN_CACHE or ~/.cache/nrptorch/stan) and return the shared-library path. A
    separate copy keeps the threaded build apart from any default build next to the original."""
    import shutil
    from pathlib import Path
    import bridgestan as bs
    src = Path(stan_file)
    cache = Path(cache_dir or os.environ.get("NRPTORCH_STAN_CACHE", Path.home() / ".cache" / "nrptorch" / "stan"))
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / f"{src.stem}_threads.stan"
    if not dst.exists() or dst.read_text() != src.read_text():
        shutil.copyfile(src, dst)
    lib = cache / f"{dst.stem}_model.so"
    if not lib.exists() or lib.stat().st_mtime < dst.stat().st_mtime:
        lib = bs.compile_model(dst, make_args=["STAN_THREADS=true"])
    return str(lib)


def from_posteriordb(name: str, pdb_path: Optional[str] = None, n_threads: Optional[int] = None, seed: int = 1,
                     cache_dir: Optional[str] = None):
    """Load a posteriordb posterior. Returns ``(density, reference)``, ``reference`` None when
    posteriordb has no reference posterior for ``name``, else a dict:

    - ``names``: the quantities the reference covers (Stan names; they may be transformed
      parameters rather than the sampled ones, e.g. ``theta`` in a non-centred model);
    - ``draws``: (chains, draws, len(names)) numpy array of reference values;
    - ``unconstrained``: (chains, draws, D) tensor when every sampled parameter is covered,
      else None.

    Compare sampler output with ``density.to_names(u, reference["names"])``. ``pdb_path``
    defaults to $NRPTORCH_POSTERIORDB. BridgeStan caches compiled models next to the Stan file."""
    import bridgestan as bs
    from posteriordb import PosteriorDatabase
    pdb_path = pdb_path or os.environ.get("NRPTORCH_POSTERIORDB")
    if pdb_path is None:
        raise ValueError("pass pdb_path or set NRPTORCH_POSTERIORDB to <posteriordb>/posterior_database")
    post = PosteriorDatabase(pdb_path).posterior(name)
    lib = compile_threaded(post.model.stan_code_file_path(), cache_dir)
    model = bs.StanModel(lib, json.dumps(post.data.values()), seed=seed)
    if "STAN_THREADS=true" not in model.model_info():
        raise RuntimeError(f"{lib} was not built with STAN_THREADS=true")
    density = StanDensity(model, n_threads=n_threads)
    try:
        ref = post.reference_draws()
    except Exception:  # posteriordb raises when no reference posterior exists
        return density, None
    names = list(ref[0].keys())
    draws = np.stack([np.stack([np.asarray(chain[n], dtype=np.float64) for n in names], -1) for chain in ref])
    C, S, _ = draws.shape
    params = density.param_names()
    unc = None
    if all(p in names for p in params):
        theta = draws[..., [names.index(p) for p in params]]
        unc = density.unconstrain(theta.reshape(C * S, len(params))).view(C, S, -1)
    return density, dict(names=names, draws=draws, unconstrained=unc)

