"""StanDensity behaviour that needs no compiled model (a stub stands in for bridgestan.StanModel):
serialization of default builds, the value/gradient contract, dtype casts, no second derivatives,
and the compile-cache key."""

import math
import threading
import time

import numpy as np
import pytest
import torch

from nrptorch import HMC, MALA, MultivariateNormalReference, Untempered
from nrptorch.stan import StanDensity, stan_path

F64 = torch.float64


class StubModel:
    """Quadratic log density -|x|^2/2 with a configurable gradient; records how many calls
    overlap in time."""

    def __init__(self, dim=2, threads=False, grad_fn=None, value_fn=None, delay=0.002):
        self.dim, self.threads, self.delay = dim, threads, delay
        self.grad_fn = grad_fn or (lambda x: -x)
        self.value_fn = value_fn or (lambda x: -0.5 * float(x @ x))
        self.active = self.max_active = 0
        self.lock = threading.Lock()

    def model_info(self):
        return f"STAN_THREADS={'true' if self.threads else 'false'}"

    def param_unc_num(self):
        return self.dim

    def _enter(self):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1

    def log_density(self, x, propto=False, jacobian=True):
        self._enter()
        return self.value_fn(x)

    def log_density_gradient(self, x, propto=False, jacobian=True):
        self._enter()
        return self.value_fn(x), np.asarray(self.grad_fn(x), dtype=np.float64)

    def param_names(self, include_tp=False, include_gq=False):
        return [f"x.{i + 1}" for i in range(self.dim)]

    def param_constrain(self, u, include_tp=False, include_gq=False):
        self._enter()
        return np.asarray(u, dtype=np.float64).copy()

    def param_unconstrain(self, theta):
        self._enter()
        return np.asarray(theta, dtype=np.float64).copy()


def _hammer(dens, what, n_callers=3):
    errors = []

    def call():
        try:
            x = torch.randn(16, dens.dim, dtype=F64, requires_grad=(what == "grad"))
            if what in ("value", "grad"):
                out = dens(x)
                if what == "grad":
                    torch.autograd.grad(out.sum(), x)
            elif what == "constrain":
                dens.constrain(x)
            elif what == "unconstrain":
                dens.unconstrain(x.detach().numpy())
            elif what == "to_names":
                dens.to_names(x, ["x[1]"])
        except Exception as e:  # surfaced in the calling thread below
            errors.append(e)
    ts = [threading.Thread(target=call) for _ in range(n_callers)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errors:
        raise errors[0]


@pytest.mark.parametrize("what", ["value", "grad", "constrain", "unconstrain", "to_names"])
def test_default_build_serializes_every_call_across_callers(what):
    """Two default-build models (separate stubs sharing one overlap counter), two densities,
    several caller threads each: no two native calls may overlap, whatever the call."""
    shared = StubModel(threads=False)
    m2 = StubModel(threads=False)
    m2.lock, m2._enter = shared.lock, shared._enter  # count overlaps across both models
    a, b = StanDensity(shared, n_threads=4), StanDensity(m2, n_threads=4)
    assert a.n_threads == 1 and not a.threaded
    errs = []
    t = threading.Thread(target=lambda: errs.append(None) if _hammer(b, what) is None else None)
    t.start()
    _hammer(a, what)
    t.join()
    assert errs == [None]  # the other caller thread finished without an exception
    assert shared.max_active == 1


def test_threaded_build_runs_rows_in_parallel():
    m = StubModel(threads=True)
    d = StanDensity(m, n_threads=4)
    d(torch.randn(64, 2, dtype=F64))
    assert m.max_active > 1
    d.close()


def test_finite_value_with_bad_gradient_is_kept_and_flagged():
    m = StubModel(grad_fn=lambda x: np.full_like(x, np.nan), delay=0)
    d = StanDensity(m, n_threads=1)
    x = torch.randn(8, 2, dtype=F64)
    v0 = d(x)
    xg = x.clone().requires_grad_(True)
    v1 = d(xg)
    g, = torch.autograd.grad(v1.sum(), xg)
    assert torch.equal(v0, v1.detach()) and torch.isfinite(v0).all()
    assert torch.isnan(g).all()
    # a gradient explorer rejects and counts it instead of silently freezing
    q = MultivariateNormalReference(torch.zeros(2, dtype=F64), torch.eye(2, dtype=F64))
    u = Untempered(stan_path(d, q), MALA(0.5), n_chains=4, dtype=F64)
    st = u.sweep(u.initialize())
    assert int(st.diagnostics.nonfinite_local) > 0


@pytest.mark.parametrize("kind", ["mala", "hmc"])
def test_gradient_exception_with_finite_value_is_flagged(kind):
    """Stan can raise in the gradient while the value is defined (e.g. integrate_1d): the value
    is kept, the gradient is NaN, and the explorer rejects and counts the step."""
    class Raising(StubModel):
        def log_density_gradient(self, x, propto=False, jacobian=True):
            raise RuntimeError("gradient failed")
    d = StanDensity(Raising(delay=0), n_threads=1)
    x = torch.randn(4, 2, dtype=F64)
    xg = x.clone().requires_grad_(True)
    v = d(xg)
    g, = torch.autograd.grad(v.sum(), xg)
    assert torch.equal(v.detach(), d(x)) and torch.isfinite(v).all() and torch.isnan(g).all()
    q = MultivariateNormalReference(torch.zeros(2, dtype=F64), torch.eye(2, dtype=F64))
    ex = MALA(0.5) if kind == "mala" else HMC(0.2, n_leapfrog=3)
    u = Untempered(stan_path(d, q), ex, n_chains=4, dtype=F64)
    st0 = u.initialize()
    st = u.sweep(st0)
    assert int(st.diagnostics.nonfinite_local) > 0 and int(st.diagnostics.local_accepts.sum()) == 0
    assert torch.equal(st.x, st0.x)


def test_minus_inf_rows_have_zero_gradient_and_float32_overflow():
    def value(x):
        if x[0] > 5:
            raise RuntimeError("outside support")
        if x[0] < -5:
            return -1e300  # finite in float64, -inf in float32
        if x[1] < -5:
            return 1e300  # overflows to +inf in float32: not a valid log density -> -inf
        return -0.5 * float(x @ x)

    def grad(x):
        return np.full_like(x, 1e300) if x[1] > 5 else -x  # overflows in float32

    m = StubModel(value_fn=value, grad_fn=grad, delay=0)
    d = StanDensity(m, n_threads=1)
    x = torch.tensor([[6.0, 0.0], [-6.0, 0.0], [0.0, 6.0], [0.5, 0.5], [0.0, -6.0]], dtype=torch.float32,
                     requires_grad=True)
    v = d(x)
    g, = torch.autograd.grad(v.sum(), x)
    assert v[0] == float("-inf") and v[1] == float("-inf") and v[4] == float("-inf")
    assert (g[4] == 0).all()
    assert (g[0] == 0).all() and (g[1] == 0).all()
    assert torch.isfinite(v[2]) and torch.isnan(g[2]).all()  # finite value, gradient overflow
    assert torch.isfinite(g[3]).all()


def test_second_derivatives_are_refused():
    d = StanDensity(StubModel(delay=0), n_threads=1)
    x = torch.zeros(1, 2, dtype=F64, requires_grad=True)
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.autograd.functional.hessian(lambda y: d(y).sum(), x)
    g, = torch.autograd.grad(d(x).sum(), x)  # ordinary first derivatives still work
    with torch.enable_grad():
        g2, = torch.autograd.grad(d(x).sum(), x)
    assert torch.equal(g, g2)


def test_cache_key_identifies_source_and_toolchain(monkeypatch, tmp_path):
    bs = pytest.importorskip("bridgestan")
    import nrptorch.stan as S
    tc = S.toolchain_identity()
    a = S.cache_key("model { }", "m")
    assert a == S.cache_key("model { }", "m", toolchain=tc)  # the real key uses the real identity
    assert S.cache_key("model { target += 0; }", "m") != a  # same file name, different model
    assert S.cache_key("model { }", "m", toolchain=tc + "x") != a
    monkeypatch.setattr(bs, "__version__", "0.0-other")
    assert S.toolchain_identity() != tc  # different BridgeStan Python package
    monkeypatch.undo()
    # native upgrade at a fixed installation path: only src/version.hpp changes
    inst = tmp_path / "bs"
    (inst / "src").mkdir(parents=True)
    (inst / "src" / "version.hpp").write_text("#define BRIDGESTAN_MAJOR 2\n")
    monkeypatch.setattr(S, "_bridgestan_root", lambda: inst)
    one = S.toolchain_identity()
    (inst / "src" / "version.hpp").write_text("#define BRIDGESTAN_MAJOR 3\n")
    assert S.toolchain_identity() != one
    assert S.compile_lock_path() == inst / ".nrptorch_compile.lock"  # one lock per installation


def test_caller_environment_does_not_reach_the_key(monkeypatch):
    pytest.importorskip("bridgestan")
    import nrptorch.stan as S
    tc = S.toolchain_identity()
    for k, v in (("CXXFLAGS_THREADS", ""), ("CPPFLAGS_OPTIM", "-ffast-math"), ("STAN_NO_RANGE_CHECKS", "true"),
                 ("MAKEFILES", "/nonexistent"), ("CXX", "clang++-does-not-exist"), ("MAKE", "false")):
        monkeypatch.setenv(k, v)
    assert S.toolchain_identity() == tc  # irrelevant: builds run in a clean environment


def test_build_subprocess_gets_only_the_passthrough_environment(monkeypatch):
    """Direct check (independent of what model_info can reveal): the compiler subprocess sees
    only PASSTHROUGH_ENV, plus the pinned compiler as a make argument."""
    import subprocess
    import nrptorch.stan as S
    seen = {}

    class Done:
        returncode, stdout, stderr = 0, "/x/model_model.so\n", ""

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, env=kw.get("env"))
        return Done()
    monkeypatch.setenv("STAN_NO_RANGE_CHECKS", "true")
    monkeypatch.setenv("CXXFLAGS", "-O0")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert S._build("m.stan", "/root", ["STAN_THREADS=true", "CXX=/usr/bin/g++"]) == "/x/model_model.so"
    assert set(seen["env"]) <= set(S.PASSTHROUGH_ENV)
    assert "CXX=/usr/bin/g++" in seen["cmd"] and "STAN_THREADS=true" in seen["cmd"]


def test_make_local_is_refused(monkeypatch, tmp_path):
    pytest.importorskip("bridgestan")
    import nrptorch.stan as S
    inst = tmp_path / "bs"
    (inst / "make").mkdir(parents=True)
    (inst / "make" / "local").write_text("CXXFLAGS += -O0\n")
    monkeypatch.setattr(S, "_bridgestan_root", lambda: inst)
    with pytest.raises(RuntimeError, match="make/local"):
        S.toolchain_identity()


def test_failing_compiler_probe_raises(monkeypatch):
    pytest.importorskip("bridgestan")
    import subprocess
    from nrptorch.stan import toolchain_identity

    class Done:
        returncode, stdout, stderr = 1, "", "broken compiler"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(RuntimeError, match="--version failed"):
        toolchain_identity()

    def missing(*a, **k):
        raise FileNotFoundError("g++")
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="cannot run the C"):
        toolchain_identity()


TINY = "parameters { real x; } model { x ~ normal(1, 2); }"


def _check_tiny(lib):
    import bridgestan as bs
    m = bs.StanModel(lib, None)
    info = m.model_info()
    assert "STAN_THREADS=true" in info and "STAN_NO_RANGE_CHECKS=false" in info
    d = StanDensity(m, n_threads=2)
    x = torch.tensor([[0.0], [3.0]], dtype=F64)
    expected = -0.5 * ((x[:, 0] - 1) / 2) ** 2 - math.log(2) - 0.5 * math.log(2 * math.pi)
    torch.testing.assert_close(d(x), expected)


@pytest.mark.slow
def test_cold_compile_in_a_polluted_environment(monkeypatch, tmp_path):
    """A real compilation into an empty cache with build-changing variables set in the caller's
    environment: the clean build still has STAN_THREADS, the key is the clean key, the
    installation lock is taken, no temporary directories remain, and a second call hits."""
    pytest.importorskip("bridgestan")
    import nrptorch.stan as S
    lock = tmp_path / "install.lock"
    monkeypatch.setattr(S, "compile_lock_path", lambda: lock)
    clean_key = S.cache_key(TINY, "tiny")
    monkeypatch.setenv("CXXFLAGS_THREADS", "")  # would drop -DSTAN_THREADS if it reached make
    monkeypatch.setenv("STAN_NO_RANGE_CHECKS", "true")
    src = tmp_path / "tiny.stan"
    src.write_text(TINY)
    lib = S.compile_threaded(str(src), cache_dir=str(tmp_path / "cache"))
    assert lib == str(tmp_path / "cache" / clean_key / "model_model.so")
    assert lock.exists()
    assert not [p for p in (tmp_path / "cache").iterdir() if p.name.startswith(".tiny")]
    _check_tiny(lib)
    assert S.compile_threaded(str(src), cache_dir=str(tmp_path / "cache")) == lib  # warm hit


@pytest.mark.slow
@pytest.mark.parametrize("installation_writable", [True, False])
def test_compile_waits_for_the_cache_lock(monkeypatch, tmp_path, installation_writable):
    """Another holder of the cache lock blocks compilation, whether or not this process can
    open the installation lock (a directory it may not write)."""
    import fcntl
    import threading
    pytest.importorskip("bridgestan")
    import nrptorch.stan as S
    inst = tmp_path / "inst"
    inst.mkdir()
    if not installation_writable:
        inst.chmod(0o500)
    monkeypatch.setattr(S, "compile_lock_path", lambda: inst / "x.lock")
    cache = tmp_path / "cache"
    cache.mkdir()
    src = tmp_path / "tiny.stan"
    src.write_text(TINY)
    started = threading.Event()
    real_build = S._build

    def build(*a, **k):  # records that compilation work began
        started.set()
        return real_build(*a, **k)
    monkeypatch.setattr(S, "_build", build)
    holder = open(cache / ".compile.lock", "a")
    fcntl.flock(holder, fcntl.LOCK_EX)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("lib", S.compile_threaded(str(src), cache_dir=str(cache))))
    try:
        with warnings_ctx(installation_writable):
            t.start()
            t.join(timeout=3)
            assert not started.is_set() and "lib" not in out  # no build work while the lock is held
            holder.close()
            t.join(timeout=300)
        assert "lib" in out
        _check_tiny(out["lib"])
    finally:
        inst.chmod(0o700)
        holder.close()


def warnings_ctx(installation_writable):
    import contextlib
    import warnings
    if installation_writable:
        return contextlib.nullcontext()
    return pytest.warns(UserWarning, match="locking per cache directory")
