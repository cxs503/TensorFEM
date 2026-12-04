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
