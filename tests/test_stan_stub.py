"""StanDensity behaviour that needs no compiled model (a stub stands in for bridgestan.StanModel):
serialization of default builds, the value/gradient contract, dtype casts, no second derivatives,
and the compile-cache key."""

import math
import threading
import time

import numpy as np
import pytest
import torch

from nrptorch import MALA, MultivariateNormalReference, Untempered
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


def _hammer(dens, need_grad, n_callers=3):
    def call():
        x = torch.randn(16, dens.dim, dtype=F64, requires_grad=need_grad)
        out = dens(x)
        if need_grad:
            torch.autograd.grad(out.sum(), x)
    ts = [threading.Thread(target=call) for _ in range(n_callers)]
    [t.start() for t in ts]
    [t.join() for t in ts]


@pytest.mark.parametrize("need_grad", [False, True])
def test_default_build_serializes_every_call_across_callers(need_grad):
    m = StubModel(threads=False)
    a, b = StanDensity(m, n_threads=4), StanDensity(m, n_threads=4)
    assert a.n_threads == 1 and not a.threaded
    t = threading.Thread(target=_hammer, args=(b, need_grad))
    t.start()
    _hammer(a, need_grad)
    t.join()
    assert m.max_active == 1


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
    with pytest.raises(RuntimeError):
        torch.autograd.functional.hessian(lambda y: d(y).sum(), x)


def test_cache_key_identifies_source_and_toolchain(monkeypatch):
    bs = pytest.importorskip("bridgestan")
    from nrptorch.stan import cache_key
    a = cache_key("model { }", "m")
    assert cache_key("model { }", "m") == a
    assert cache_key("model { target += 0; }", "m") != a  # same file name, different model
    monkeypatch.setattr(bs, "__version__", "0.0-other")
    assert cache_key("model { }", "m") != a  # different BridgeStan
