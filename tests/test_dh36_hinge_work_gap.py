import numpy as np
import pytest

from scripts.verify_dh36_hinge_work_gap import hinge_work


def test_horizontal_ridge_crossing_edge_of_yielded_strip():
    # A unit y strip on a one-metre plate reaches its minimum moment at
    # y=0. Choose the amplitude to saturate this moment inside the patch.
    field = dict(x_strip_pressure_Pa=0., y_strip_pressure_Pa=8., twist_pressure_Pa=0.,
                 core_halfwidths_m=[], airy_amplitudes_N=[], redistribution_patches_m=[])
    terms = hinge_work(np.zeros(2), np.array([1.,0.]), 4., 2, (2.,1.), (.5,1.),
                       field, 1., 1., 3)
    assert terms == pytest.approx(dict(inside=0., outside=6.))


def test_rotated_normal_splits_saturated_uniaxial_moment(monkeypatch):
    from scripts import verify_dh36_hinge_work_gap as gap
    # M=diag(-1,0), mp=1. The diagonal normal takes half the principal moment.
    monkeypatch.setattr(gap, "moment_at", lambda x, *args: (-np.ones_like(x), np.zeros_like(x), np.zeros_like(x)))
    field = dict(core_halfwidths_m=[], redistribution_patches_m=[])
    args = (np.zeros(2), np.ones(2), 1., 1, (2.,2.), (2.,2.), field, 1., 1., 3)
    assert hinge_work(*args, component="capacity")["inside"] == pytest.approx(0.)
    assert hinge_work(*args, component="direction")["inside"] == pytest.approx(np.sqrt(2)/2)
