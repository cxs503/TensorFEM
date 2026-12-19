import numpy as np
import pytest

from tensorfem.floating_edge_contact import Indentation, Plate, Sheet
from tensorfem.ice_edge_solid import solid_patch


@pytest.fixture(scope="module")
def sheet():
    return Sheet(1.39e9,1.04,592000.,2397000.)


@pytest.fixture(scope="module")
def plate(sheet):
    return Plate(sheet,.125,96)


def test_floating_rigid_translation_and_constant_curvature(plate):
    p=plate
    rhs=np.zeros(len(p.mask))
    rhs[::3]=p.areas*p.sheet.k*.01
    u=p.solve(rhs)
    np.testing.assert_allclose(u[::3],.01,rtol=0,atol=1e-9)
    np.testing.assert_allclose(p.principal(u),0.,rtol=0,atol=.1)
    # Constant uniaxial curvature, exact linear rotational field.
    u.fill(0.)
    u[1::3]=np.repeat(p.xy,len(p.xy))*.0001
    expected=6*p.sheet.rigidity*.0001/p.sheet.h**2
    np.testing.assert_allclose(p.principal(u),expected,rtol=1e-9)


def test_contact_complementarity_and_limit(plate):
    c=Indentation(plate,friction=0.)
    assert c.evaluate(0.)[0]["vertical_N"]==0.
    r,history,_,_=c.failure()
    assert 0<r["capped_m2"]<=r["contact_m2"]
    assert r["horizontal_N"]/r["vertical_N"]==pytest.approx(np.tan(np.pi/6))
    assert c.evaluate(r["bracket_m"][0])[0]["index"]<1<=r["index"]
    for sample in history:
        assert sample["vertical_balance"]<1e-6 and sample["residual"]<1e-6
        assert sample["linear_residual"]<1e-6
        assert sample["projected_pressure_Pa"]<=plate.sheet.crushing
    with pytest.raises(ValueError):
        c.evaluate(1.51)


def test_consistent_circular_patch_and_independent_thin_plate(sheet):
    # Hankel integral of a uniform disk on an infinite Kirchhoff plate.
    # This compares two models. Shear deformation is present only in MITC.
    from scipy.integrate import quad
    from scipy.special import j1
    p=Plate(sheet,.125,96,quarter=True)
    u=p.circle(4.,1e5)
    exact=1e5/(np.pi*4)*quad(lambda x:j1(4*x)/(sheet.rigidity*x**4+sheet.k),
                            0,100,limit=500,epsabs=1e-13)[0]
    assert abs(u[0]/exact-1)<.01
    assert abs(p.areas@u[::3]*sheet.k*4/1e5-1)<1e-6


def test_half_face_transfer_and_stale_state(plate):
    c=Indentation(plate)
    row,u,_=c.evaluate(.42)
    metrics,_,_,_,peak=solid_patch(c,u,n=4)
    assert metrics["force_error"]<1e-12
    assert metrics["moment_error"]<1e-12
    assert metrics["load_half_N"][0]*2==pytest.approx(row["horizontal_N"])
    assert metrics["load_half_N"][2]*2==pytest.approx(row["vertical_N"])
    assert metrics["free_residual"]<1e-7
    assert peak.max()>0.
    c.evaluate(.41)
    with pytest.raises(ValueError):
        solid_patch(c,u,n=4)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Sheet(0.,1.,5e5,1e6)
    with pytest.raises(ValueError):
        Sheet(1e9,1.,5e5,np.nan)
