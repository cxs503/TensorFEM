import time, sys
sys.path.insert(0, "src")
import numpy as np
import skfem
from skfem import (ElementQuad2, ElementQuad1, ElementVector, Basis, FacetBasis,
                   LinearForm, asm, condense, solve)
from skfem.models.elasticity import linear_elasticity

CORNERS = np.array(((0.0, 0.0), (48.0, 44.0), (48.0, 60.0), (0.0, 44.0)))
YOUNG, POISSON = 1.0, 1.0/3.0
TRACTION_Y = 1.0/16.0

def skfem_mesh(n):
    from skfem import MeshQuad
    grid = np.linspace(0.0, 1.0, n+1)
    mesh = MeshQuad.init_tensor(grid, grid)
    xi, eta = mesh.p[0].copy(), mesh.p[1].copy()
    mesh.p[0] = 48.0*xi
    mesh.p[1] = 44.0*xi + 44.0*eta - 28.0*xi*eta
    return mesh

for n in (8, 16):
    t0 = time.time()
    mesh = skfem_mesh(n)
    elem = ElementVector(ElementQuad2())
    basis = Basis(mesh, elem)
    K = asm(linear_elasticity(2* (YOUNG*POISSON/((1+POISSON)*(1-2*POISSON)))*(YOUNG/(2*(1+POISSON)))/((YOUNG*POISSON/((1+POISSON)*(1-2*POISSON)))+2*(YOUNG/(2*(1+POISSON)))), YOUNG/(2*(1+POISSON))), basis)
    facets = mesh.facets_satisfying(lambda x: np.abs(x[0]-48.0)<1e-9)
    fbasis = FacetBasis(mesh, elem, facets=facets)
    @LinearForm
    def traction(v, w):
        return TRACTION_Y*v.value[1]
    f = asm(traction, fbasis)
    D = basis.get_dofs(lambda x: np.abs(x[0])<1e-9)
    u = solve(*condense(K, f, D=D))
    uy = u[basis.nodal_dofs[1,:]]
    node_x, node_y = mesh.p
    mid = int(np.argmin((node_x-48.0)**2+(node_y-52.0)**2))
    print(f"skfem_quad2 n={n:3d} ndof={basis.N:6d} nelem={mesh.t.shape[1]:5d} uy_mid={uy[mid]:.6f} wall={time.time()-t0:.2f}s", flush=True)
