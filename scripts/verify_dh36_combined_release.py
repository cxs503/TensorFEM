"""Release membrane force and bending moment together from five committed DH36 states."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.optimize import root

from tensorfem.equibiaxial_section import equibiaxial_section_path
from tensorfem.layered_shell4_plasticity import LayeredShell4Model, LayeredShell4State, element_response
from verify_layered_shell_reverse_bending import fiber_response


def shell_response(material, layers):
    xy = torch.tensor([[-.5,-.5], [.5,-.5], [.5,.5], [-.5,.5]], dtype=torch.float64)
    nodes = torch.column_stack((xy, xy.new_zeros(4)))
    model = LayeredShell4Model(nodes, torch.tensor([[0,1,2,3]]), layers=layers, gauss_thickness=True, **material)
    modes = xy.new_zeros(4,6,2)
    modes[:, :2, 0] = xy
    modes[:, 3, 1], modes[:, 4, 1] = -xy[:, 1], xy[:, 0]
    modes = modes.reshape(24,2)

    def evaluate(point, history):
        u = modes @ modes.new_tensor(point)
        f, _, _, state = element_response(model, 0, u, history, compute_tangent=False)
        # Virtual work on a unit square is twice the resultant in one principal direction.
        return (.5 * modes.T @ f).numpy(), state

    return evaluate, LayeredShell4State.virgin(model).points[0]


def free_state(resultants, start, material):
    t = material['thickness']
    modulus = material['young']/(1-material['poisson'])
    # Use dimensionless variables [strain, thickness*curvature] and normalize each equation.
    scale = np.array([modulus*t, modulus*t*t/12])
    variables = np.array([1.,t])
    x = np.asarray(start)*variables
    def residual(trial):
        return resultants(trial/variables)/scale
    predictor = x-residual(x)
    solved = root(residual, predictor, tol=1.e-10)
    point = solved.x/variables
    loads = resultants(point)
    if not np.all(np.isfinite(loads)) or abs(loads[0]) > 1.e-5 or abs(loads[1]) > 1.e-7:
        raise ArithmeticError("free membrane and bending resultants did not reach equilibrium")
    return point, loads


def fibre_quadrature(path, material):
    t = material['thickness']
    modulus = material['young']/(1-material['poisson'])
    def stress(z):
        return fiber_response([strain+curvature*z for strain,curvature in path], modulus,
                              material['yield_stress'], material['hardening'])[0]
    edges = np.linspace(-t/2,t/2,65)
    result = np.zeros(2)
    for lo,hi in zip(edges[:-1],edges[1:]):
        result[0] += quad(stress,lo,hi,epsabs=1.e-6,epsrel=1.e-10)[0]
        result[1] += quad(lambda z: z*stress(z),lo,hi,epsabs=1.e-8,epsrel=1.e-10)[0]
    return result


def measure(reference):
    material = reference['material_SI']
    path = [(r['midplane_strain'],r['curvature_per_m']) for r in reference['combined_strain_path']]
    controls, rows = [], []
    for i, point in enumerate(path):
        history = path[:i+1]
        def resultants(p):
            r = equibiaxial_section_path([*history,p], **material)[-1]
            return np.array([r.membrane_force,r.bending_moment])
        free, _ = free_state(resultants,point,material)
        force, moment = fibre_quadrature([*history,free],material)
        if abs(force)>1.e-4 or abs(moment)>1.e-6:
            raise ArithmeticError("independent fibre stresses do not equilibrate at the continuous free state")
        controls.append(dict(step=i+1, midplane_strain=free[0], curvature_per_m=free[1],
                             fibre_force_N_per_m=force, fibre_moment_N=moment))
    for layers in (5,9,17):
        evaluate, state = shell_response(material,layers)
        for i, point in enumerate(path):
            # A release is a side calculation. Continue the prescribed path from its loaded state.
            _, state = evaluate(point,state)
            free, loads = free_state(lambda p: evaluate(p,state)[0],point,material)
            rows.append(dict(layers=layers, step=i+1, midplane_strain=free[0], curvature_per_m=free[1],
                             force_N_per_m=loads[0], moment_N=loads[1],
                             strain_error=free[0]-controls[i]['midplane_strain'],
                             curvature_error_per_m=free[1]-controls[i]['curvature_per_m']))
    return dict(material_SI=material, imposed_path=path, continuous=controls, shell=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--check-against',type=Path)
    args = p.parse_args()
    result = measure(json.loads(args.source.read_bytes()))
    if args.check_against:
        old = json.loads(args.check_against.read_bytes())
        assert result.keys() == old.keys() and result['material_SI'] == old['material_SI']
        np.testing.assert_array_equal(result['imposed_path'],old['imposed_path'])
        for key in ('continuous','shell'):
            for row, expected in zip(result[key],old[key],strict=True):
                assert row.keys()==expected.keys()
                for k in row:
                    np.testing.assert_allclose(row[k],expected[k],rtol=1.e-10,atol=1.e-9)
    print(json.dumps(result,indent=2,allow_nan=False))
