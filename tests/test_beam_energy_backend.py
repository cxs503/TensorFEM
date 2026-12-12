import numpy as np
import pytest

from tensorfem.beam_large_deflection import solve_corotational_beam


@pytest.mark.parametrize("mode,chunk", [("reverse", None), ("forward", None), ("reverse", 3)])
def test_beam_backend_preserves_solution(mode, chunk):
    settings = dict(n_elements=8, ea=1e4, tip_force=1., load_steps=6)
    reference = solve_corotational_beam(**settings)
    got = solve_corotational_beam(**settings, derivative_backend=mode, ad_chunk_size=chunk)
    assert reference.converged and got.converged
    np.testing.assert_allclose(got.displacement, reference.displacement, atol=1e-9, rtol=1e-9)
    assert got.residual_norm <= 1e-8
    assert abs(got.tip_y-0.30172)/0.30172 < .02


def test_beam_backend_rejects_invalid_options():
    with pytest.raises(ValueError, match="derivative_backend"):
        solve_corotational_beam(derivative_backend="unknown")
    with pytest.raises(ValueError, match="ad_chunk_size"):
        solve_corotational_beam(ad_chunk_size=4)
