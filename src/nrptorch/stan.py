"""Stan models as nrptorch densities, via BridgeStan; posteriordb loading.

Optional dependencies: ``bridgestan`` (and a C++ toolchain to compile models), ``posteriordb``
for ``from_posteriordb``. The core library never imports this module.

Space: BridgeStan's unconstrained parameter space, log density with the change-of-variables
Jacobian (``jacobian=True``) and normalizing constants (``propto=False``). This is exactly
nrptorch's convention (densities on R^D, constraints by reparametrization). Stan programs do
not separate prior and likelihood, so a path is built with ``log_target`` and a reference
chosen by the caller (``stan_path``).

Evaluation is on the CPU in float64 (Stan's own arithmetic), one row at a time inside
BridgeStan, spread over a thread pool (the ctypes calls release the GIL). Stan's autodiff stack
(used by gradients, and inside some functions such as algebraic solvers even for values) is
thread-safe only in models compiled with STAN_THREADS=true: concurrent gradient calls on a
default build abort the process as soon as Stan throws an error (verified 3 Dec 2026).
``from_posteriordb`` always compiles with STAN_THREADS. ``StanDensity`` on a default build
serializes every native call (values, gradients and constrain/unconstrain transforms, since
transformed parameters may call solvers that use autodiff) across all callers and all
default-build densities in the process (one global lock). Do not mix threaded and default builds
of any models in one process (BridgeStan's own warning).

Value / gradient contract (the same point gives the same value with or without a gradient):
- the value is -inf where Stan returns a nonfinite value or raises (outside the support,
  numerical failure), and its gradient is zero there;
- a finite value whose gradient is nonfinite (in float64, or after casting to the input
  dtype), or whose gradient evaluation raises while the value evaluation succeeds, is kept; the
  gradient is returned as NaN so gradient explorers reject and count it (``nonfinite_local``)
  instead of the failure being disguised as zero density;
- values that overflow the input dtype become -inf.
Only first derivatives are provided: second differentiation (e.g. Hessians for a Laplace
reference) raises; use ``model.log_density_hessian`` directly. Inputs on another
device/dtype are copied to CPU float64 and results copied back, so a Stan density can be used
by samplers running on the GPU, at the cost of the transfers.
"""

from __future__ import annotations

import json
import contextlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from .paths import GeometricPath

_DEFAULT_BUILD_LOCK = threading.Lock()  # serializes every call into non-STAN_THREADS models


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
        # autograd enables grad mode inside backward only when building a graph for higher
        # derivatives (create_graph=True, e.g. torch.autograd.functional.hessian); the saved
        # gradient is a constant, so those would silently be zero: refuse
        if torch.is_grad_enabled():
            raise RuntimeError("StanDensity provides first derivatives only; use model.log_density_hessian")
        (grad,) = ctx.saved_tensors
        return g_out[:, None] * grad, None


class StanDensity:
    """Batched log density of a BridgeStan model: ``density(x)`` maps (N, D) -> (N,).

    ``model``: a ``bridgestan.StanModel``. ``n_threads``: worker threads (default: all cores),
    used only with a STAN_THREADS build. See the module docstring for the value/gradient
    contract. ``close()`` releases the worker threads."""

    def __init__(self, model, n_threads: Optional[int] = None):
        self.model = model
        self.dim = model.param_unc_num()
        self.threaded = "STAN_THREADS=true" in model.model_info()
        self.n_threads = (n_threads or os.cpu_count() or 1) if self.threaded else 1
        self._pool = ThreadPoolExecutor(self.n_threads) if self.n_threads > 1 else None

    @property
    def threaded_gradients(self) -> bool:  # kept for callers of the first version
        return self.threaded

    def _native(self):
        """Context for any call into the model: the global lock on default builds."""
        return contextlib.nullcontext() if self.threaded else _DEFAULT_BUILD_LOCK

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _rows(self, x: np.ndarray, need_grad: bool):
        m = self.model
        N = x.shape[0]
        lp = np.empty(N)
        grad = np.zeros((N, self.dim)) if need_grad else None

        def work(lo, hi):
            for i in range(lo, hi):
                if need_grad:
                    try:
                        v, g = m.log_density_gradient(x[i], propto=False, jacobian=True)
                    except RuntimeError:
                        v, g = None, None  # gradient failed: is the value itself defined?
                    if v is None:
                        v = _value_or_minus_inf(m, x[i])
                        if np.isfinite(v):
                            lp[i], grad[i] = v, np.nan  # finite value, unusable gradient
                        else:
                            lp[i] = -np.inf
                    elif np.isfinite(v):
                        lp[i], grad[i] = v, g  # a nonfinite gradient is kept and flagged below
                    else:
                        lp[i] = -np.inf
                else:
                    lp[i] = _value_or_minus_inf(m, x[i])

        if not self.threaded:
            with _DEFAULT_BUILD_LOCK:
                work(0, N)
        elif self._pool is None or N < 2 * self.n_threads:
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
        out = torch.from_numpy(lp).to(dtype=x.dtype)
        out = torch.where(torch.isfinite(out), out, torch.full_like(out, float("-inf")))  # dtype overflow
        g = None
        if need_grad:
            g = torch.from_numpy(grad).to(dtype=x.dtype)
            dead = out == float("-inf")
            bad = ~dead & ~torch.isfinite(g).all(-1)  # finite value, gradient unusable (any dtype)
            g = torch.where(dead[:, None], torch.zeros_like(g), g)
            g = torch.where(bad[:, None], torch.full_like(g, float("nan")), g)
            g = g.to(x.device)
        return out.to(x.device), g

    def __call__(self, x: Tensor) -> Tensor:
        if x.requires_grad:
            return _StanLogDensity.apply(x, self)
        return self._eval(x, False)[0]

    # ------------------------------------------------------------ transforms
    def param_names(self, include_tp: bool = False) -> list[str]:
        """Constrained parameter names, optionally followed by transformed parameters, Stan
        style ``theta[1]`` (BridgeStan's ``theta.1`` converted). Generated quantities are not
        supported."""
        return [_bs_to_stan_name(n) for n in self.model.param_names(include_tp=include_tp, include_gq=False)]

    def constrain(self, u: Tensor, include_tp: bool = False) -> np.ndarray:
        """(N, D) unconstrained -> (N, P) constrained parameters (and transformed parameters
        with ``include_tp``), ordered as ``param_names(include_tp)``."""
        un = np.ascontiguousarray(u.detach().to("cpu", torch.float64))
        with self._native():
            return np.stack([self.model.param_constrain(np.ascontiguousarray(row), include_tp=include_tp,
                                                        include_gq=False) for row in un])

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
        with self._native():
            return torch.from_numpy(np.stack([self.model.param_unconstrain(np.ascontiguousarray(row))
                                              for row in theta]))


def _value_or_minus_inf(m, x) -> float:
    try:
        v = m.log_density(x, propto=False, jacobian=True)
    except RuntimeError:  # BridgeStan raises outside the support / on Stan errors
        return -np.inf
    return v if np.isfinite(v) else -np.inf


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


MAKE_ARGS = ("STAN_THREADS=true",)


# Builds run in a subprocess with a clean environment (only these variables pass through) and an
# explicitly pinned compiler, so no Make or compiler variable of the caller can change the build
# (a denylist cannot be complete: GNU Make reads many variables, and empty values matter).
PASSTHROUGH_ENV = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")


def _bridgestan_root():
    from pathlib import Path
    from bridgestan.compile import get_bridgestan_path
    return Path(get_bridgestan_path()).resolve()


def default_compiler() -> str:
    """Absolute path of the compiler builds are pinned to (BridgeStan's platform default)."""
    import shutil
    import sys
    name = "clang++" if sys.platform == "darwin" else "g++"
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"C++ compiler {name!r} not found on PATH")
    return os.path.realpath(path)


def check_build_configuration() -> None:
    """The only build input not controlled by the clean environment is BridgeStan's own
    make/local file: refuse to build when it exists (use a BridgeStan installation without it)."""
    local = _bridgestan_root() / "make" / "local"
    if local.exists():
        raise RuntimeError(f"{local} customizes the Stan build; nrptorch's cache supports only the default "
                           "configuration (remove it or use another BridgeStan installation)")


def make_args(cxx: Optional[str] = None) -> list[str]:
    return [*MAKE_ARGS, f"CXX={cxx or default_compiler()}"]


def toolchain_identity() -> str:
    """What besides the model source determines the compiled library: the BridgeStan Python
    version, the native installation (path and the contents of src/version.hpp), the pinned
    compiler (path and checked ``--version``) and the make arguments."""
    import hashlib
    import subprocess
    import bridgestan as bs
    root = _bridgestan_root()
    check_build_configuration()
    cxx = default_compiler()
    try:
        r = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"cannot run the C++ compiler {cxx!r}: {e}") from e
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"{cxx} --version failed: {r.stderr.strip()[:200]}")
    vfile = root / "src" / "version.hpp"
    native = hashlib.sha256(vfile.read_bytes()).hexdigest() if vfile.exists() else "no-version-file"
    return "\0".join([bs.__version__, str(root), native, cxx, r.stdout, *make_args(cxx)])


def cache_key(source: str, stem: str, toolchain: Optional[str] = None) -> str:
    """Directory name of a compiled model: the file stem plus a hash of the source text and the
    toolchain identity (``toolchain_identity``). A changed model, BridgeStan version or compiler
    gives a new library path, so such a library is never reused or already loaded under the same
    name, and different models with the same file name never collide. Not covered: edits inside
    the BridgeStan installation other than its version, and build tools found on PATH other than
    the compiler; use a stable, unmodified BridgeStan installation."""
    import hashlib
    tc = toolchain if toolchain is not None else toolchain_identity()
    h = hashlib.sha256("\0".join([source, tc]).encode()).hexdigest()[:16]
    return f"{stem}-{h}"


def compile_lock_path():
    """Lock shared by every nrptorch compilation using this BridgeStan installation (different
    models and caches still share BridgeStan's own build products)."""
    return _bridgestan_root() / ".nrptorch_compile.lock"


class _CompileLocks:
    """Always the cache-directory lock, then (same order everywhere, so no deadlock) the
    installation lock when it can be opened: processes sharing a cache always exclude each
    other, and processes sharing an installation do whenever they can write its lock."""

    def __init__(self, cache):
        self.cache = cache

    def __enter__(self):
        import fcntl
        import warnings
        self.files = []
        try:
            self.files.append(open(self.cache / ".compile.lock", "a"))
            fcntl.flock(self.files[0], fcntl.LOCK_EX)
            try:
                f = open(compile_lock_path(), "a")
            except OSError as e:
                warnings.warn(f"cannot open {compile_lock_path()} ({e}); locking per cache directory only")
            else:
                self.files.append(f)
                fcntl.flock(f, fcntl.LOCK_EX)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for f in reversed(self.files):
            f.close()  # releases the flock


def _build(stan_file, root, args) -> str:
    """Run BridgeStan's compiler in a subprocess with the clean environment."""
    import subprocess
    import sys
    env = {k: os.environ[k] for k in PASSTHROUGH_ENV if k in os.environ}
    code = ("import sys, bridgestan as bs; bs.set_bridgestan_path(sys.argv[1]); "
            "print(bs.compile_model(sys.argv[2], make_args=sys.argv[3:]))")
    r = subprocess.run([sys.executable, "-c", code, str(root), str(stan_file), *args],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Stan compilation failed:\n{(r.stderr or r.stdout)[-2000:]}")
    return r.stdout.strip().splitlines()[-1]


def compile_threaded(stan_file: str, cache_dir: Optional[str] = None) -> str:
    """Compile ``stan_file`` with STAN_THREADS=true into a content-addressed directory under
    ``cache_dir`` (default $NRPTORCH_STAN_CACHE or ~/.cache/nrptorch/stan); return the library
    path. The build runs in a clean environment with a pinned compiler (only BridgeStan's
    default configuration is supported), under ``_CompileLocks``, and the directory is published
    with an atomic rename, so concurrent processes never see a partial library. Models with
    ``#include`` are refused (their dependencies would not be part of the cache key)."""
    import shutil
    import tempfile
    from pathlib import Path
    src = Path(stan_file)
    source = src.read_text()
    if "#include" in source:
        raise NotImplementedError(f"{src}: models with #include are not supported by the cache")
    cache = Path(cache_dir or os.environ.get("NRPTORCH_STAN_CACHE", Path.home() / ".cache" / "nrptorch" / "stan"))
    cache.mkdir(parents=True, exist_ok=True)
    key = cache_key(source, src.stem)
    final = cache / key
    lib = final / "model_model.so"
    if lib.exists():
        return str(lib)
    with _CompileLocks(cache):
        if lib.exists():  # another process finished while we waited
            return str(lib)
        tmp = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=cache))
        try:
            (tmp / "model.stan").write_text(source)
            built = Path(_build(tmp / "model.stan", _bridgestan_root(), make_args()))
            if built.name != "model_model.so":
                built.rename(tmp / "model_model.so")
            os.rename(tmp, final)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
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

    - ``comparable``: the subset of ``names`` that are parameters or transformed parameters
      (generated quantities in a reference cannot be computed from draws here).

    Compare sampler output with ``density.to_names(u, reference["comparable"])``.
    ``pdb_path`` defaults to $NRPTORCH_POSTERIORDB. Models are compiled with STAN_THREADS into
    the content-addressed cache of ``compile_threaded``. A posterior without a reference gives
    None; a declared reference that cannot be read raises."""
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
    if not post.posterior_info.get("reference_posterior_name"):
        return density, None
    ref = post.reference_draws()  # declared present: read errors propagate
    names = list(ref[0].keys())
    draws = np.stack([np.stack([np.asarray(chain[n], dtype=np.float64) for n in names], -1) for chain in ref])
    C, S, _ = draws.shape
    params = density.param_names()
    unc = None
    if all(p in names for p in params):
        theta = draws[..., [names.index(p) for p in params]]
        unc = density.unconstrain(theta.reshape(C * S, len(params))).view(C, S, -1)
    known = set(density.param_names(include_tp=True))
    return density, dict(names=names, draws=draws, unconstrained=unc, comparable=[n for n in names if n in known])

