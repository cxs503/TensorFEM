"""Geometry, benchmark observables and discrete adjoints on a fitted channel."""

import math
import pytest
import torch

from tensorfem.flow.cylinder import cylinder_channel, cylinder_step, solve_cylinder


def test_fitted_wall_and_channel_profile():
    n = 4
    shift = torch.tensor((0.004, -0.003), dtype=torch.float64)
    mesh = cylinder_channel(n, log_radius=0.02, offset=shift)
    assert mesh.cells.shape == (14 * n**2, 9)
    assert mesh.minimum_jacobian_bound > 0
    assert torch.equal(mesh.cells, cylinder_channel(n).cells)
    assert mesh.wall.unique().numel() == 8 * n
    center = 0.2 + shift
    radius = 0.05 * math.exp(0.02)
    distance = torch.linalg.vector_norm(mesh.coordinates[mesh.wall] - center, dim=-1)
    torch.testing.assert_close(distance, torch.full_like(distance, radius))
    expected = shift.new_tensor([[-radius, 0.0], [radius, 0.0]]) + center
    torch.testing.assert_close(mesh.coordinates[mesh.probes], expected)
    assert mesh.velocity_bc[mesh.wall].abs().sum() == 0
    assert torch.isnan(mesh.velocity_bc[mesh.outlet[1:-1]]).all()
    assert float(mesh.velocity_bc[mesh.inlet, 0].max()) == pytest.approx(0.3, abs=2e-4)
    assert float(mesh.discharge(mesh.initial)) == pytest.approx(0.082, abs=1e-14)


def test_invalid_channel():
    for args in (
        dict(n=3),
        dict(n=0),
        dict(mean_speed=True),
        dict(log_radius=complex(0, 1)),
        dict(offset=torch.zeros(2, dtype=torch.complex64)),
        dict(mean_speed=float("nan")),
        dict(offset=torch.zeros(3)),
        dict(log_radius=0.7),
        dict(offset=torch.tensor([0.06, 0.0])),
    ):
        with pytest.raises(ValueError):
            cylinder_channel(**args)


def test_steady_dfg_refinement():
    # Stationary DFG 2D-1 data on the TU Dortmund benchmark page.
    pytest.importorskip("scipy")
    reference = torch.tensor([5.57953523384, 0.010618948146, 0.11752016697], dtype=torch.float64)
    errors = []
    for n in (4, 8):
        t = torch.zeros((), dtype=torch.float64, requires_grad=True)
        mesh, state = solve_cylinder(n, log_radius=t, backend="scipy")
        loads = torch.stack(mesh.loads(state))
        errors.append((loads.detach() / reference - 1).abs())
        assert state.residual < 1e-10
        assert abs(float(mesh.discharge(state.velocity).detach()) - 0.082) < 1e-11
        (slope,) = torch.autograd.grad(loads[0], t)
        assert 6.4 < float(slope) < 6.6
    assert (errors[1] < errors[0]).all()
    assert (errors[1] < reference.new_tensor([0.0003, 0.003, 0.008])).all()


def test_nonzero_shape_adjoint():
    design = torch.tensor([0.02, 0.001, -0.002], dtype=torch.float64, requires_grad=True)

    def drag(x):
        mesh, state = solve_cylinder(2, log_radius=x[0], offset=x[1:], backend="torch", tol=1e-12)
        return mesh.loads(state)[0]

    (grad,) = torch.autograd.grad(drag(design), design)
    point = design.detach()
    for i, h in enumerate((1e-5, 1e-6, 1e-6)):
        shift = torch.zeros_like(point)
        shift[i] = h
        fd = (drag(point + shift) - drag(point - shift)) / (2 * h)
        torch.testing.assert_close(grad[i], fd, rtol=2e-6, atol=1e-8)


def test_transient_adjoint_includes_both_histories():
    # The third step depends on two nonzero velocity fields, each depending on U.
    def drag(speed):
        mesh = cylinder_channel(2, mean_speed=speed)
        older = None
        previous = torch.zeros_like(mesh.coordinates)
        for _ in range(3):
            state = cylinder_step(mesh, previous, 0.01, older=older, backend="torch", tol=1e-12)
            older, previous = previous, state.velocity
        flux = mesh.discharge(previous).detach()
        torch.testing.assert_close(flux, 0.41 * speed.detach(), rtol=1e-10, atol=1e-12)
        return mesh.loads(state)[0]

    speed = torch.ones((), dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(drag(speed), speed)
    point = speed.detach()
    h = 1e-5
    fd = (drag(point + h) - drag(point - h)) / (2 * h)
    torch.testing.assert_close(grad, fd, rtol=2e-6, atol=1e-8)


def test_snapshot_preserves_solution_and_q2_order(tmp_path):
    import xml.etree.ElementTree as ET
    from benchmarks.flow_cylinder import write_snapshot

    mesh, state = solve_cylinder(2)
    out = tmp_path / "field.vtu"
    write_snapshot(out, mesh, state)
    with pytest.raises(FileExistsError):
        write_snapshot(out, mesh, state)
    tree = ET.parse(out)
    fields = {
        node.attrib["Name"]: torch.tensor(
            [float(x) for x in node.text.split()], dtype=torch.float64
        )
        for node in tree.iter("DataArray")
    }
    torch.testing.assert_close(fields["velocity"].view(-1, 3)[:, :2], state.velocity)
    torch.testing.assert_close(fields["pressure"][state.pressure_nodes], state.pressure)
    conn = fields["connectivity"].long().view(-1, 9)
    assert (fields["types"] == 28).all()
    assert torch.equal(conn, mesh.cells[:, [0, 2, 8, 6, 1, 5, 7, 3, 4]])
    torch.testing.assert_close(
        fields["pressure"][conn[:, 8]], fields["pressure"][conn[:, :4]].mean(dim=1)
    )
    assert fields["vorticity_z_center"].isfinite().all()
    assert fields["vorticity_z_center"].abs().max() > 0


def test_lift_cycle_detection():
    from benchmarks.flow_cylinder import cycle_metrics

    rows = [
        dict(time=i * 0.01, cd=3.0, cl=math.cos(2 * math.pi * i / 40), dp=2.0) for i in range(130)
    ]
    assert cycle_metrics(rows, 1.0) == {"cycles": 0}
    stats = cycle_metrics(rows, 0.0)
    assert stats["cycles"] == 2
    assert stats["St_multicycle"] == pytest.approx(0.25)
    assert stats["last_cycle"]["cl_amplitude"] == pytest.approx(2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_unsteady_shape_adjoint():
    def run(device):
        t = torch.tensor(0.02, dtype=torch.float64, device=device, requires_grad=True)
        mesh = cylinder_channel(2, mean_speed=1.0, log_radius=t)
        older = torch.zeros_like(mesh.coordinates)
        first = cylinder_step(mesh, older, 0.01, backend="torch")
        state = cylinder_step(mesh, first.velocity, 0.01, older=older, backend="torch")
        cd, cl, dp = mesh.loads(state)
        (slope,) = torch.autograd.grad(cd, t)
        return torch.stack((cd, cl, dp, slope)).detach().cpu()

    torch.testing.assert_close(run("cuda"), run("cpu"), rtol=1e-7, atol=1e-9)
