"""Independent balances, feedback and sensitivities of the compliant channel."""

from dataclasses import replace
import math

import pytest
import torch

from tensorfem.flow.fsi import Panel, advance_panel
from tensorfem.flow.solver import solve


def rigid_step(p, speed, previous):
    x = p.reference
    bc = torch.full_like(x, torch.nan)
    bc[p.inlet, 0] = speed * p.parabola
    bc[p.inlet, 1] = 0
    bc[p.bottom] = 0
    bc[p.top] = 0
    return solve(x, p.cells, bc, p.viscosity, previous=previous, dt=0.1)


def test_rigid_limit_analytic_pressure_and_transfer():
    p = Panel(4, 2)
    x, y = p.reference.T
    u = torch.stack((0.6 * y * (1 - y), torch.zeros_like(x)), 1)
    flow = rigid_step(p, 0.1, u)
    pressure = 12 * p.viscosity * 0.1 * (4 - x)
    torch.testing.assert_close(flow.velocity, u, rtol=0, atol=1e-11)
    torch.testing.assert_close(flow.pressure, pressure[flow.pressure_nodes], rtol=0, atol=1e-11)
    wall = -flow.reaction[p.interface, 1]
    f = p.transfer.T @ wall
    # Two unit Hermite elements under p = 0.03 (4-x) give 0.06 at the
    # midpoint displacement DOF by symmetry and exact quadrature.
    assert float(f[2]) == pytest.approx(0.06, abs=1e-11)
    pts = x[p.interface]
    torch.testing.assert_close(f[::2].sum(), wall.sum())
    torch.testing.assert_close(f[::2] @ pts[::2] + f[1::2].sum(), wall @ pts)
    q = torch.arange(f.numel(), dtype=f.dtype).sin()
    torch.testing.assert_close(q @ f, wall @ (p.transfer @ q))


def test_real_two_way_feedback_and_balances():
    p = Panel(4, 2)
    old = p.rest()
    rigid = rigid_step(p, 0.1, old.fluid_velocity)
    rigid_load = -p.transfer.T @ rigid.reaction[p.interface, 1]
    step = advance_panel(p, old, 0.1, 0.1)
    assert 0 < step.load[2] < 0.95 * rigid_load[2]
    assert step.state.displacement[2] > 1e-4
    assert (step.flow.pressure - rigid.pressure).abs().max() > 0.01
    assert (step.flow.velocity[p.outlet] - rigid.velocity[p.outlet]).abs().max() > 0.001
    follow = advance_panel(p, step.state, 0.1, 0.1)
    for step in (step, follow):
        new = step.state
        assert step.iterations > 1
        assert max(step.force_residual, step.motion_residual) <= 1e-9
        assert abs(step.mass_defect) < 1e-11
        assert abs(step.work_defect) < 1e-12
        assert abs(step.energy_defect) < 1e-10
        assert step.energy > 0
        assert torch.equal(new.fluid_velocity[p.top], step.mesh_velocity[p.top])
        dy = p.transfer @ ((new.velocity + old.velocity) / 2)
        torch.testing.assert_close(new.fluid_velocity[p.interface, 1], dy, atol=1e-13, rtol=0)
        imbalance = p.stiffness @ new.displacement + p.mass @ new.acceleration - step.load
        assert imbalance[2:-2].abs().max() < 5e-9
        old = new


def test_zero_and_failed_steps_do_not_advance_history():
    p = Panel(4, 2)
    z = p.rest()
    s = advance_panel(p, z, 0.1, 0.0)
    assert s.energy == 0 and s.iterations == 1
    assert not s.flow.velocity.any()
    with pytest.raises(RuntimeError, match="panel coupling failed"):
        advance_panel(p, z, 0.1, 0.1, max_iterations=1)
    assert not any(t.any() for t in vars(z).values())
    bad = z.displacement.clone()
    bad[3] = 5.0
    # Nodal depths are positive, but a Q2 Bernstein depth control is negative.
    assert (1 + p.transfer @ bad).min() > 0
    with pytest.raises(ValueError, match="positive-depth"):
        advance_panel(p, replace(z, displacement=bad), 0.1, 0.1)
    bad[0] = 1.0
    with pytest.raises(ValueError, match="clamp"):
        advance_panel(p, replace(z, displacement=bad), 0.1, 0.1)
    with pytest.raises(ValueError, match="dt"):
        advance_panel(p, z, 0.0, 0.1)
    with pytest.raises(ValueError, match="rigidity"):
        Panel(rigidity=-1.0)


def test_two_step_coupled_derivatives():
    def response(args):
        speed, rigidity, viscosity, mass, dt = args
        p = Panel(4, 2, rigidity=rigidity, viscosity=viscosity, mass_per_length=mass)
        state = p.rest()
        for fraction in (0.5, 1.0):
            step = advance_panel(p, state, dt, fraction * speed, tolerance=1e-11)
            state = step.state
        return torch.stack([state.displacement[2], step.flow.pressure[0]])

    x = torch.tensor([0.1, 0.2, 0.025, 3.0, 0.1], dtype=torch.float64)
    grad = torch.autograd.functional.jacobian(response, x)
    assert grad[0, 0] > 0 and grad[0, 1] < 0 and grad[0, 3] < 0
    for i, dx in enumerate(torch.diag(1e-5 * x)):
        fd = (response(x + dx) - response(x - dx)) / (2 * dx[i])
        assert torch.isfinite(fd).all() and (fd.abs() > 1e-5).all()
        torch.testing.assert_close(grad[:, i], fd, rtol=1e-5, atol=1e-11)


def test_pulse_time_refinement():
    p = Panel(4, 1)

    def history(count):
        state = p.rest()
        values = []
        for i in range(1, count + 1):
            speed = 0.1 * math.sin(math.pi * i / count) ** 2
            state = advance_panel(p, state, 1 / count, speed).state
            values.append(state.displacement[2])
        return torch.stack(values)

    a, b, c = map(history, (4, 8, 16))
    e1 = (a - b[1::2]).square().mean().sqrt()
    e2 = (b - c[1::2]).square().mean().sqrt()
    assert 0 < e2 < 0.85 * e1


def test_implicit_tangent_when_predictor_is_exact():
    p = Panel(4, 2)
    z = p.rest()

    def step(speed):
        return advance_panel(p, z, 0.1, speed, tolerance=1e-12)

    speed = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    s = step(speed)
    assert s.iterations == 1 and s.energy == 0
    h = 0.001
    left, right = step(-h), step(h)
    for value, a, b in [
        (s.state.displacement[2], left.state.displacement[2], right.state.displacement[2]),
        (s.flow.pressure[0], left.flow.pressure[0], right.flow.pressure[0]),
    ]:
        (ad,) = torch.autograd.grad(value, speed, retain_graph=True)
        assert ad > 1e-3
        torch.testing.assert_close(ad, (b - a) / (2 * h), rtol=1e-5, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for device parity")
def test_cuda_panel_displacement_and_tangent():
    def run(device):
        panel = Panel(4, 2, device=device)
        speed = panel.reference.new_tensor(0.1, requires_grad=True)
        step = advance_panel(panel, panel.rest(), 0.1, speed, backend="torch", tolerance=1e-11)
        center = step.state.displacement[2]
        (derivative,) = torch.autograd.grad(center, speed)
        assert center.device.type == derivative.device.type == device
        return torch.stack([center.detach(), derivative]).cpu()

    torch.testing.assert_close(run("cuda"), run("cpu"), rtol=1e-6, atol=1e-9)


def test_deformed_hydrostatic_equilibrium_converges():
    # A constant horizontal acceleration b gives p(x)=b(x-4), u=0, with a
    # closed inlet. Projected vertical traction is p dx even on the curved
    # panel. The quintic below solves EI y''''=p with both ends clamped.
    def errors(nx):
        ei, b = 0.2, -0.1
        panel = Panel(nx, nx // 4, rigidity=ei)
        s = panel.reference[panel.interface[::2], 0] - 1
        length = 2.0
        B = b / (120 * ei)
        A = (-3 * b) / (24 * ei) + 2 * length * B
        z = s * (length - s)
        y = z**2 * (A + B * s)
        slope = 2 * z * (length - 2 * s) * (A + B * s) + B * z**2
        q = torch.stack([y, slope], 1).flatten()
        assert q[nx // 2].item() == pytest.approx(1 / 24)
        state = replace(panel.rest(), displacement=q)
        body = torch.zeros_like(panel.reference)
        body[:, 0] = b
        for _ in range(5):
            step = advance_panel(panel, state, 0.1, 0.0, body_force=body, tolerance=1e-11)
            state = step.state
        pressure = b * (panel.reference[step.flow.pressure_nodes, 0] - 4)
        return torch.stack(
            [
                (state.displacement[::2] - y).abs().max(),
                (state.displacement[1::2] - slope).abs().max(),
                state.fluid_velocity.abs().max(),
                (step.flow.pressure - pressure).abs().max(),
            ]
        )

    coarse, medium, fine = map(errors, (4, 8, 16))
    assert (medium < coarse).all()
    assert (fine < 0.3 * medium).all()
    assert (fine < fine.new_tensor([1e-6, 1e-5, 1e-5, 1e-5])).all()
