"""Q4 section reversal on a unit plate with two fixed and two adiabatic walls."""
import argparse
import json
import math

import torch

from tensorfem.thermal import (ThermalModel, solve_transient_thermal, thermal_element_flux,
                               thermal_element_nodal_heat_steps)


def measure(n, *, double_reversal=False):
    x = torch.linspace(0., 1., n+1, dtype=torch.float64)
    nodes = torch.cartesian_prod(x, x)
    ids = torch.arange(len(nodes)).reshape(n+1, n+1)
    elements = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1)
    fixed = ids[[0, -1]].flatten()
    model = ThermalModel(nodes, elements.reshape(-1, 4), 1., 1., 1., fixed,
                         1-nodes[fixed, 0], element_type="q4")
    # cos(4πy) has zero normal derivative at both transverse walls and is periodic.
    u, v = nodes.T
    if double_reversal:
        roots = x.new_tensor([.003, .015])
        modes = x.new_tensor([3., 5.])*math.pi
        coefficients = torch.linalg.solve(torch.exp(-roots[:, None]*modes**2), torch.ones_like(roots))
        amplitudes = coefficients/(modes*torch.cos(3*modes/8))
        axial = amplitudes @ torch.sin(modes[:, None]*u)
    else:
        axial = .15*torch.sin(5*math.pi*u)
    initial = 1-u + torch.sin(3*math.pi*u)*torch.cos(4*math.pi*v) + axial
    steps = 2*n if double_reversal else n
    time = torch.linspace(0., .025 if double_reversal else .012, steps+1, dtype=x.dtype)
    result = solve_transient_thermal(model, time, initial, theta=.5, sparse=True)
    face = 3*n//8
    # On uniform rectangles q_x is constant in x and linear in y per element.
    # Midpoint quadrature integrates it across each edge; average the two traces.
    flux = thermal_element_flux(model, result.temperature)[..., 0].reshape(len(time), n, n)
    power = flux[:, face-1:face+1].mean(dim=(1, 2))
    # The consistent-capacity weak form independently accounts for heat
    # crossing the section from the left and entering the right subdomain.
    nodal = thermal_element_nodal_heat_steps(model, result).reshape(steps, n, n, 4)
    outgoing = -nodal[:, face-1, :, 1:3].sum(dim=(1, 2))
    incoming = nodal[:, face, :, [0, 3]].sum(dim=(1, 2))
    if double_reversal:
        # Four adjacent Q4 column fluxes give the centered fourth-order
        # nodal gradient on this uniform mesh with smooth conductivity.
        column = flux[:, face-2:face+2].mean(dim=2)
        power = column @ x.new_tensor([-1., 7., 7., -1.])/12
    indices = torch.nonzero(power.sign().diff()).flatten()
    intervals = time.diff()*(power[:-1]+power[1:])/2
    if double_reversal:
        assert len(indices) == 2 and power[0] > 0 and power[-1] > 0
        times = time[indices]-time.diff()[indices]*power[indices]/power.diff()[indices]
        before = .5*power[indices]*(times-time[indices])
        after = .5*power[indices+1]*(time[indices+1]-times)
        i, j = indices.tolist()
        lobes = torch.stack((intervals[:i].sum()+before[0], after[0]+intervals[i+1:j].sum()+before[1],
                             after[1]+intervals[j+1:].sum()))
        def cumulative(t):
            return t+torch.expm1(-t[:, None]*modes**2) @ (coefficients/modes**2)
        exact = cumulative(torch.cat((time[:1], roots, time[-1:]))).diff()
        history_error = outgoing.cumsum(0)-cumulative(time[1:])
        west = nodal[:, 0, :, [0, 3]].sum(dim=(1, 2))
        east = nodal[:, -1, :, 1:3].sum(dim=(1, 2))
        net = torch.stack((west-outgoing, incoming+east), dim=1).cumsum(0)
        # Tensor-product trapezoid weights exactly integrate each bilinear Q4.
        weights = torch.ones_like(x)/n
        weights[[0, -1]] *= .5
        column = (result.temperature[1:]-initial).reshape(steps, n+1, n+1) @ weights
        cell = (column[:, :-1]+column[:, 1:])/(2*n)
        storage = torch.stack((cell[:, :face].sum(dim=1), cell[:, face:].sum(dim=1)), dim=1)
        return dict(n=n, steps=steps, subdomain_balance_J=(storage-net).abs().max().item(), reversal_times_s=times.tolist(), analytic_reversal_times_s=roots.tolist(),
                    signed_lobe_heat_J=lobes.tolist(), analytic_signed_lobe_heat_J=exact.tolist(),
                    reversal_error_s=(times-roots).abs().max().item(), directional_error_J=(lobes-exact).abs().max().item(),
                    weak_section_history_error_J=history_error.abs().max().item(),
                    weak_section_mismatch_J=(outgoing-incoming).cumsum(0).abs().max().item(),
                    split_step_residual_J=(before+after-intervals[indices]).abs().max().item())
    assert len(indices) == 1 and power[0] < 0 < power[-1]
    i = indices.item()
    root = time[i]-time.diff()[i]*power[i]/(power[i+1]-power[i])
    left = -intervals[:i].sum()-.5*power[i]*(root-time[i])
    right = intervals[i+1:].sum()+.5*power[i+1]*(time[i+1]-root)

    rate = 25*math.pi**2
    amplitude = .75*math.pi*math.cos(15*math.pi/8)
    reference_root = math.log(amplitude)/rate
    def primitive(t):
        return t+amplitude*math.expm1(-rate*t)/rate
    reference_left = -primitive(reference_root)
    reference_right = primitive(.012)+reference_left
    exact_history = time + amplitude*torch.expm1(-rate*time)/rate
    return dict(n=n, steps=n, reversal_s=root.item(), analytic_reversal_s=reference_root,
                reversal_error_s=abs(root.item()-reference_root),
                left_right_heat_J=[left.item(), right.item()],
                analytic_left_right_heat_J=[reference_left, reference_right],
                directional_error_J=max(abs(left.item()-reference_left), abs(right.item()-reference_right)),
                weak_section_history_error_J=(outgoing.cumsum(0)-exact_history[1:]).abs().max().item(),
                weak_section_mismatch_J=(outgoing-incoming).cumsum(0).abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--double-reversal", action="store_true", help="verify three signed heat intervals")
    args = parser.parse_args()
    sizes = (16, 32, 64, 128) if args.double_reversal else (16, 32, 64)
    runs = [measure(n, double_reversal=args.double_reversal) for n in sizes]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("directional_error_J", "reversal_error_s", "weak_section_history_error_J"):
        assert all(b[key] < a[key]/3.5 for a, b in zip(runs, runs[1:]))
    assert max(row["weak_section_mismatch_J"] for row in runs) < 1e-12
    if args.double_reversal:
        assert max(row["subdomain_balance_J"] for row in runs) < 1e-12
        assert max(row["split_step_residual_J"] for row in runs) < 1e-12
