"""Q4 section reversal on a unit plate with two fixed and two adiabatic walls."""
import json
import math

import torch

from tensorfem.thermal import (ThermalModel, solve_transient_thermal, thermal_element_flux,
                               thermal_element_nodal_heat_steps)


def measure(n):
    x = torch.linspace(0., 1., n+1, dtype=torch.float64)
    nodes = torch.cartesian_prod(x, x)
    ids = torch.arange(len(nodes)).reshape(n+1, n+1)
    elements = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1)
    fixed = ids[[0, -1]].flatten()
    model = ThermalModel(nodes, elements.reshape(-1, 4), 1., 1., 1., fixed,
                         1-nodes[fixed, 0], element_type="q4")
    # cos(4πy) has zero normal derivative at both transverse walls and is periodic.
    u, v = nodes.T
    initial = 1-u + torch.sin(3*math.pi*u)*torch.cos(4*math.pi*v) + .15*torch.sin(5*math.pi*u)
    time = torch.linspace(0., .012, n+1, dtype=x.dtype)
    result = solve_transient_thermal(model, time, initial, theta=.5, sparse=True)
    face = 3*n//8
    # On uniform rectangles q_x is constant in x and linear in y per element.
    # Midpoint quadrature integrates it across each edge; average the two traces.
    flux = thermal_element_flux(model, result.temperature)[..., 0].reshape(len(time), n, n)
    power = flux[:, face-1:face+1].mean(dim=(1, 2))
    indices = torch.nonzero(power.sign().diff()).flatten()
    assert len(indices) == 1 and power[0] < 0 < power[-1]
    i = indices.item()
    root = time[i]-time.diff()[i]*power[i]/(power[i+1]-power[i])
    intervals = time.diff()*(power[:-1]+power[1:])/2
    left = -intervals[:i].sum()-.5*power[i]*(root-time[i])
    right = intervals[i+1:].sum()+.5*power[i+1]*(time[i+1]-root)

    # The consistent-capacity weak form independently accounts for heat
    # crossing the section from the left and entering the right subdomain.
    nodal = thermal_element_nodal_heat_steps(model, result).reshape(n, n, n, 4)
    outgoing = -nodal[:, face-1, :, 1:3].sum(dim=(1, 2))
    incoming = nodal[:, face, :, [0, 3]].sum(dim=(1, 2))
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
    runs = [measure(n) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("directional_error_J", "reversal_error_s", "weak_section_history_error_J"):
        assert all(b[key] < a[key]/3.5 for a, b in zip(runs, runs[1:]))
    assert max(row["weak_section_mismatch_J"] for row in runs) < 1e-12
