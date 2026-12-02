import numpy as np
import pytest

from nrptorch import diagnostics as dg

az = pytest.importorskip("arviz")


def ar1(S, C, phi, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((S, C))
    e = rng.standard_normal((S, C))
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, S):
        x[t] = phi * x[t - 1] + e[t]
    return x


def arviz_value(fn, x, **kw):
    import xarray as xr  # noqa: F401
    data = az.convert_to_dataset({"v": x.T[:, :, None]})  # (chain, draw, 1)
    out = fn(data, **kw)["v"].values
    return float(np.asarray(out).ravel()[0])


@pytest.mark.parametrize("phi,C,S,seed", [(0.0, 4, 500, 0), (0.9, 8, 1000, 1), (0.99, 4, 2000, 2),
                                          (-0.5, 2, 301, 3)])
def test_ess_and_rhat_match_arviz(phi, C, S, seed):
    x = ar1(S, C, phi, seed)
    x[:, 0] += 0.3  # some between-chain shift for R-hat
    for mine, method, kw in ((dg.ess_bulk, "bulk", {}), (dg.ess_tail, "tail", {"prob": 0.05}),
                             (dg.ess_mean, "mean", {})):
        ref = arviz_value(az.ess, x, method=method, **kw)
        assert mine(x) == pytest.approx(ref, rel=1e-6), method
    assert dg.rhat(x) == pytest.approx(arviz_value(az.rhat, x, method="rank"), rel=1e-8)


def test_binary_indicator_and_degenerate():
    rng = np.random.default_rng(4)
    ind = (ar1(800, 6, 0.95, 5) > 0.4).astype(float)
    assert dg.ess_mean(ind) == pytest.approx(arviz_value(az.ess, ind, method="mean"), rel=1e-6)
    assert dg.ess_bulk(ind) == pytest.approx(arviz_value(az.ess, ind, method="bulk"), rel=1e-6)
    assert np.isnan(dg.ess(np.ones((100, 4))))


def test_ar1_ess_close_to_theory():
    phi, S, C = 0.8, 20000, 4
    x = ar1(S, C, phi, 7)
    theory = S * C * (1 - phi) / (1 + phi)
    assert dg.ess_mean(x) == pytest.approx(theory, rel=0.1)


def test_nonfinite_rejected_and_frozen_chains_flagged():
    x = ar1(200, 4, 0.5, 9)
    x[3, 1] = np.nan
    with pytest.raises(ValueError):
        dg.ess_bulk(x)
    frozen = np.repeat(np.array([[0.0, 0.0, 1.0, 1.0]]), 100, 0)
    assert dg.rhat(frozen) == np.inf
