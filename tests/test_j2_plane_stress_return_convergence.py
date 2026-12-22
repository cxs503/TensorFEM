"""Regression: plane-stress return must not expose unconverged trial states."""
import math

import pytest
import torch

from tensorfem.j2_plane_stress import (
    J2PlaneStressMaterial, MembraneState, plane_stress_return,
)


@pytest.mark.parametrize("nu", [0.3, 0.49])
@pytest.mark.parametrize("hard", [0.0, 10000.0])
@pytest.mark.parametrize("budget", [0, 1])
def test_local_budget_exhaustion(nu, hard, budget):
    mat = J2PlaneStressMaterial(210000.0, nu, 300.0, hard)
    st = MembraneState.virgin(1)
    old = st.clone()
    strain = torch.tensor([[0.012, 0.0, 0.003]], dtype=torch.float64)
    with pytest.raises(ValueError if budget == 0 else RuntimeError,
                       match="positive" if budget == 0 else "did not converge"):
        plane_stress_return(mat, strain, st, max_iter=budget)
    for key in ("plastic_strain", "alpha", "eps_zz"):
        assert torch.equal(getattr(st, key), getattr(old, key))


@pytest.mark.parametrize("nu", [0.3, 0.49])
@pytest.mark.parametrize("hard", [0.0, 10000.0])
def test_signed_uniaxial_history(nu, hard):
    E, Y = 210000.0, 300.0
    mat = J2PlaneStressMaterial(E, nu, Y, hard)
    st = MembraneState.virgin(1)
    p = a = 0.0
    for e in [0., .001, .004, .006, .004, .002, 0., -.002, -.006, 0., .005]:
        trial = E * (e - p)
        dg = max(0., (abs(trial) - Y - hard * a) / (E + hard))
        work = (Y + hard * a) * dg + .5 * hard * dg * dg
        p += math.copysign(dg, trial)
        a += dg
        sig = E * (e - p)
        lat = -nu * sig / E - .5 * p
        old = st.clone()
        s, new, w, _, d = plane_stress_return(
            mat, torch.tensor([[e, lat, 0.]], dtype=torch.float64), st)
        assert abs(float(s[0, 0]) - sig) / Y <= 1e-10
        assert abs(float(s[0, 1])) / Y <= 1e-10
        actual = float(d["stress_3d"][:, 2, 2].abs().max())
        assert actual == d["sigma_zz_max_abs"]
        assert actual <= 1e-11 * Y
        assert abs(float(new.alpha[0]) - a) <= 1e-10
        assert abs(float(new.plastic_strain[0, 0, 0]) - p) <= 1e-10
        assert abs(float(w[0]) - work) <= 1e-10
        for key in ("plastic_strain", "alpha", "eps_zz"):
            assert torch.equal(getattr(st, key), getattr(old, key))
        st = new
