import math

import pytest

from tensorfem.thermal_goal import thermal_goal

pytest.importorskip("scipy")


def series(k):
    # Sine expansion for -k Laplace T = 1, homogeneous boundary. Bound
    # the omitted double tail by the two strips using sum_{m>M} m^-4.
    odd = range(1, 402, 2)
    c = 64 / (k * math.pi**6)
    value = c * math.fsum(1 / (i*i*j*j*(i*i+j*j)) for i in odd for j in odd)
    return value, value + c * 2 * (math.pi**2/6) / (3*401**3)


@pytest.mark.parametrize("k", [.4, 1., 3.2])
@pytest.mark.parametrize("backend", ["analytic", "ad", "implicit_ad", "sparse", "fd"])
def test_continuous_square_enclosure_and_discrete_sensitivity(k, backend):
    row = thermal_goal(8, conductivity=k, backend=backend)
    lo, hi = series(k)
    assert row.lower <= lo < hi <= row.upper
    assert row.derivative_lower <= -hi/k < -lo/k <= row.derivative_upper
    assert row.derivative == pytest.approx(-row.value/k, rel=1e-8 if backend == "fd" else 1e-11)
    assert row.midpoint == pytest.approx(row.lower + row.radius)
    assert not row.meets_budget


@pytest.mark.parametrize("domain", ["square", "L"])
def test_implicit_and_dense_agree(domain):
    before = math.inf
    for n in [4, 8, 16]:
        sparse = thermal_goal(n, domain=domain, backend="implicit_ad")
        dense = thermal_goal(n, domain=domain, backend="ad")
        assert sparse.derivative == pytest.approx(dense.derivative, abs=1e-11)
        assert sparse.value == pytest.approx(dense.value, abs=1e-11)
        assert sparse.stationarity < 1e-8
        assert sparse.radius < before
        before = sparse.radius


def test_budget_rejection_and_refinement():
    coarse = thermal_goal(16, backend="implicit_ad")
    fine = thermal_goal(24, backend="implicit_ad")
    assert not coarse.meets_budget and fine.meets_budget
    assert coarse.lower < fine.lower < fine.upper < coarse.upper
    lo, hi = series(1.)
    assert max(abs(fine.midpoint-lo), abs(fine.midpoint-hi)) < 1e-4


@pytest.mark.parametrize("step", [1e-3, 1e-4, 1e-5, 1e-6])
def test_fd_step_sweep(step):
    fd = thermal_goal(5, domain="L", backend="fd", fd_relative_step=step)
    ad = thermal_goal(5, domain="L", backend="ad")
    assert fd.derivative == pytest.approx(ad.derivative, rel=2*step**2+1e-8)


@pytest.mark.parametrize("kwargs", [
    dict(n=1), dict(n=3.5), dict(n=4, conductivity=0), dict(n=4, budget=math.nan),
    dict(n=4, domain="hole"), dict(n=4, backend="approx"), dict(n=4, fd_relative_step=1),
])
def test_reject_invalid_contract(kwargs):
    with pytest.raises(ValueError):
        thermal_goal(**kwargs)
