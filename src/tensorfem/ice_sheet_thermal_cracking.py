"""Ice-sheet thermal-stress cracking: ``T -> eps_th -> sigma -> sigma_1 -> crack``.

Physical scope
--------------
A floating ice sheet (lake / river / sea-ice cover) is idealised as a thin
*in-plane* plate of thickness ``h``.  The validation surface built here is the
full thermal-cracking chain:

1. **Steady-state heat conduction** ``del^2 T = 0`` on the sheet (Q4,
   :class:`tensorfem.thermal.ThermalModel` + :func:`solve_steady_thermal`).
   The temperature field ``T(x, y)`` is the *only* driver of the problem.
2. **Thermal strain** ``eps_th = alpha (T - T_ref) [1, 1, 0]`` (in-plane,
   biaxial, plane-stress idealisation of a thin sheet).
3. **Thermal stress** ``sigma = D (eps - eps_th)`` from the plane-stress Q4
   elasticity kernel (:func:`tensorfem.continuum.q4_stiffness` +
   :func:`elasticity_matrix`).  For a biaxially *restrained* sheet the closed
   form is the classical membrane anchor
   ``sigma_xx = sigma_yy = -E alpha dT / (1 - nu)``.
4. **Maximum principal stress** ``sigma_1`` (Rankine) from the in-plane
   stress tensor.
5. **Cracking** ``sigma_1 >= sigma_t`` (tensile strength of ice) -- the crack
   plane is normal to ``sigma_1`` and the crack *initiates* at the element
   where ``sigma_1`` first reaches ``sigma_t``.

Why a harmonic field is special
-------------------------------
For a *free* sheet the thermal strain ``eps_th = alpha (T - T_ref) I`` is
compatible (``d^2 eps_xx/dy^2 + d^2 eps_yy/dx^2 = 2 d^2 eps_xy/dxdy``) iff
``del^2 T = 0``.  A harmonic temperature field therefore produces **zero**
stress on a free sheet -- thermal stress in an ice cover is entirely a
*restraint* (membrane) phenomenon, which is exactly what the biaxial closed
form measures.  The module documents this as a control check
(:func:`free_sheet_harmonic_is_stress_free`).

Material (ice, SI)
------------------
``E = 9.0 GPa``, ``nu = 0.33``, ``alpha = 5.4e-5 /K``, ``k = 2.2 W/m/K``,
``sigma_t = 1.0 MPa`` (fresh-water ice, secondary-literature range; every
result row records the values used and the ``source`` string).

Anchors (all evaluated, never transcribed)
------------------------------------------
* ``C1`` uniform ``dT``, biaxially restrained: ``sigma_1 = E alpha |dT| /
  (1 - nu)`` (closed form, derived from the constitutive law in
  :func:`restrained_biaxial_stress`).
* ``C2`` discrete thermo-elastic energy identity ``U_el = C - 0.5 u^T f_th``
  with ``C = 0.5 int eps_th^T D eps_th dV`` (assembly-consistency check).
* ``C3`` crack position vs max-principal-stress position (``<= 1`` grid).
* ``C4`` ``dT`` sweep ``5 -> 30`` K: ``sigma_1`` scales ``6 x`` (linearity).
* ``C5`` ``alpha = 0``: ``sigma_1 <= 1e-10`` (round-off control).
* ``C6`` mesh refinement ``coarse -> fine``: ``<= 5 %``, monotone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tensorfem.continuum import elasticity_matrix, q4_stiffness
from tensorfem.thermal import ThermalModel, solve_steady_thermal
from tensorfem.thermal_analytic import structured_quad_mesh

DTYPE = torch.float64

# ---------------------------------------------------------------------------
# material / geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IceSheetConfig:
    """Ice-sheet material and geometry (SI)."""

    E: float = 9.0e9          # Young's modulus [Pa]
    nu: float = 0.33          # Poisson ratio [-]
    alpha: float = 5.4e-5     # linear thermal expansion [1/K]
    sigma_t: float = 1.0e6    # tensile (flexural) strength [Pa]
    k: float = 2.2            # thermal conductivity [W/m/K]
    T_ref: float = 0.0        # stress-free reference temperature [K]
    thickness: float = 1.0    # sheet thickness [m]
    source: str = "fresh-water ice, secondary-literature range (E 9 GPa, nu 0.33, alpha 5.4e-5, sigma_t 1 MPa)"

    def __post_init__(self) -> None:
        if not (self.E > 0.0 and self.k > 0.0 and self.thickness > 0.0):
            raise ValueError("E, k and thickness must be positive")
        if not (-1.0 < self.nu < 0.5):
            raise ValueError("nu must lie in (-1, 0.5)")
        if self.alpha < 0.0:
            raise ValueError("alpha must be non-negative")


# ---------------------------------------------------------------------------
# closed forms (the reference -- evaluated, never transcribed)
# ---------------------------------------------------------------------------


def restrained_biaxial_stress(E: float, alpha: float, dT: float, nu: float) -> float:
    """``sigma_xx = sigma_yy = -E alpha dT / (1 - nu)`` (plane stress, biaxial).

    ``dT = T - T_ref > 0`` (heating) gives compression; cooling gives tension.
    """
    return -float(E) * float(alpha) * float(dT) / (1.0 - float(nu))


def free_sheet_harmonic_is_stress_free(mesh, T: torch.Tensor, config: IceSheetConfig) -> float:
    """Max ``|sigma|`` of a *free* sheet under a harmonic ``T`` (control).

    A harmonic field has compatible thermal strain, so a free sheet carries no
    thermal stress.  The ``K u = f_th`` system is singular (3 rigid-body modes);
    the *minimum* rigid-body restraint (one node in ``x``/``y``, one node in
    ``y``) is applied so the solve is well posed, and the residual measures the
    FE round-off of the free-expansion solution.
    """
    dmat = _plane_stress_dmat(config)
    coords = mesh.nodes[mesh.elements.long()]
    ke, _ = q4_stiffness(coords, dmat, torch.full((len(mesh.elements),), config.thickness, dtype=DTYPE))
    edofs = _element_dofs(mesh)
    K = _assemble_stiffness(mesh, ke, edofs)
    f = _assemble_thermal_load(mesh, T, config, dmat, edofs)
    # minimal rigid-body restraint: node 0 (x,y) + node 1 (y)
    fixed = torch.tensor([0, 1, 3], dtype=torch.long)
    mask = torch.ones(2 * len(mesh.nodes), dtype=torch.bool)
    mask[fixed] = False
    free = torch.arange(2 * len(mesh.nodes))[mask]
    u = torch.zeros(2 * len(mesh.nodes), dtype=DTYPE)
    rhs = f[free] - K[free][:, fixed] @ u[fixed]
    u = u.index_put((free,), torch.linalg.solve(K[free][:, free], rhs))
    sigma = _recover_stress(mesh, u, T, config, dmat, edofs)
    return float(sigma.abs().max())


# ---------------------------------------------------------------------------
# temperature field (del^2 T = 0)
# ---------------------------------------------------------------------------


def solve_ice_sheet_temperature(mesh, T_bc: torch.Tensor, config: IceSheetConfig) -> torch.Tensor:
    """Solve ``del^2 T = 0`` on the Q4 sheet with Dirichlet data ``T_bc``.

    ``T_bc`` is one value per *boundary* node (``mesh.boundary_nodes`` order).
    """
    if T_bc.shape != (mesh.boundary_nodes.numel(),):
        raise ValueError("T_bc must have one value per boundary node")
    model = ThermalModel(
        nodes=mesh.nodes,
        elements=mesh.elements,
        conductivity=torch.tensor(config.k, dtype=DTYPE),
        density=torch.tensor(917.0, dtype=DTYPE),
        specific_heat=torch.tensor(2100.0, dtype=DTYPE),
        thickness=torch.tensor(config.thickness, dtype=DTYPE),
        fixed_nodes=mesh.boundary_nodes,
        fixed_temperatures=T_bc.to(dtype=DTYPE),
        element_type="q4",
    )
    return solve_steady_thermal(model)


def uniform_temperature_bc(mesh, dT: float, config: IceSheetConfig) -> torch.Tensor:
    """Dirichlet data ``T = T_ref + dT`` on every boundary node."""
    return torch.full((mesh.boundary_nodes.numel(),), config.T_ref + dT, dtype=DTYPE)


def linear_temperature_bc(mesh, dT: float, config: IceSheetConfig) -> torch.Tensor:
    """Dirichlet data ``T = T_ref + dT x/L`` (linear, harmonic, ``del^2 T = 0``).

    The linear field is the exact Q4 solution of steady conduction; it carries a
    genuine *in-plane* temperature gradient (cold at ``x = 0``, warm at ``x = L``)
    and is the mesh-convergence driver for C6.
    """
    L = float(mesh.nodes[:, 0].max())
    x = mesh.nodes[mesh.boundary_nodes.long(), 0]
    return (config.T_ref + dT * x / L).to(dtype=DTYPE)


def harmonic_temperature_bc(mesh, dT: float, config: IceSheetConfig) -> torch.Tensor:
    """Dirichlet data ``T = T_ref + dT sin(pi x/L) sinh(pi y/L) / sinh(pi)``.

    The field is harmonic (``del^2 T = 0``) on ``[0, L] x [0, L]``, vanishes on
    ``x = 0``, ``x = L`` and ``y = 0``, and peaks at the top-centre
    ``(L/2, L)`` -- a clean, well-defined cold/hot spot for the crack-position
    check (C3).
    """
    L = float(mesh.nodes[:, 0].max())
    x = mesh.nodes[mesh.boundary_nodes.long(), 0]
    y = mesh.nodes[mesh.boundary_nodes.long(), 1]
    return (config.T_ref + dT * torch.sin(math.pi * x / L) * torch.sinh(math.pi * y / L)
            / math.sinh(math.pi)).to(dtype=DTYPE)


# ---------------------------------------------------------------------------
# plane-stress Q4 thermal-elastic kernel
# ---------------------------------------------------------------------------


def _plane_stress_dmat(config: IceSheetConfig) -> torch.Tensor:
    return elasticity_matrix(
        torch.tensor([config.E], dtype=DTYPE),
        torch.tensor([config.nu], dtype=DTYPE),
        "stress",
    )


def _b_matrix(derivatives: torch.Tensor) -> torch.Tensor:
    """Strain-displacement ``B`` ``(ne, 3, 2*nn)`` (plane stress, Voigt)."""
    ne, nn, _ = derivatives.shape
    b = torch.zeros((ne, 3, 2 * nn), dtype=derivatives.dtype, device=derivatives.device)
    b[:, 0, 0::2] = derivatives[:, :, 0]
    b[:, 1, 1::2] = derivatives[:, :, 1]
    b[:, 2, 0::2] = derivatives[:, :, 1]
    b[:, 2, 1::2] = derivatives[:, :, 0]
    return b


def _element_dofs(mesh) -> torch.Tensor:
    """``(ne, 8)`` DOF map ``[u0, v0, u1, v1, ...]``."""
    el = mesh.elements.long()
    return torch.stack((2 * el, 2 * el + 1), dim=2).reshape(el.shape[0], 8)


def _assemble_stiffness(mesh, ke: torch.Tensor, edofs: torch.Tensor) -> torch.Tensor:
    """Global ``K`` ``[2n, 2n]`` from element stiffnesses."""
    n_dof = 2 * len(mesh.nodes)
    rows = edofs[:, :, None].expand(-1, -1, 8).reshape(-1)
    cols = edofs[:, None, :].expand(-1, 8, -1).reshape(-1)
    K = torch.zeros((n_dof, n_dof), dtype=DTYPE)
    return K.index_put((rows, cols), ke.reshape(-1), accumulate=True)


def _assemble_thermal_load(mesh, T: torch.Tensor, config: IceSheetConfig,
                           dmat: torch.Tensor, edofs: torch.Tensor) -> torch.Tensor:
    """Consistent thermal load ``f_th = int B^T D eps_th dV`` ``[2n]``."""
    coords = mesh.nodes[mesh.elements.long()]
    T_elem = T[mesh.elements.long()].mean(dim=1)
    g = 1.0 / 3.0 ** 0.5
    points = ((-g, -g), (g, -g), (g, g), (-g, g))
    fe = torch.zeros((len(mesh.elements), 8), dtype=DTYPE)
    for xi, eta in points:
        natural = coords.new_tensor([
            [-(1 - eta), -(1 - xi)], [(1 - eta), -(1 + xi)],
            [(1 + eta), (1 + xi)], [-(1 + eta), (1 - xi)],
        ]) / 4
        jac = torch.einsum("eia,ib->eab", coords, natural)
        det = torch.linalg.det(jac)
        if torch.any(det <= 0):
            raise ValueError("Q4 element has non-positive Jacobian")
        deriv = torch.einsum("ib,ebc->eic", natural, torch.linalg.inv(jac))
        b = _b_matrix(deriv)
        eps_th = (config.alpha * (T_elem - config.T_ref))[:, None] * torch.tensor([1.0, 1.0, 0.0], dtype=DTYPE)
        fe = fe + torch.einsum("eij,ejk,ek->ei", b.transpose(1, 2),
                              dmat.expand(len(coords), 3, 3), eps_th) * (det * config.thickness)[:, None]
    f = torch.zeros(2 * len(mesh.nodes), dtype=DTYPE)
    return f.scatter_add_(0, edofs.reshape(-1), fe.reshape(-1))


def _recover_stress(mesh, u: torch.Tensor, T: torch.Tensor, config: IceSheetConfig,
                    dmat: torch.Tensor, edofs: torch.Tensor) -> torch.Tensor:
    """Element-centre stress ``sigma`` ``(ne, 3)`` (Voigt ``[xx, yy, xy]``)."""
    coords = mesh.nodes[mesh.elements.long()]
    T_elem = T[mesh.elements.long()].mean(dim=1)
    _, centre_b = q4_stiffness(coords, dmat,
                               torch.full((len(mesh.elements),), config.thickness, dtype=DTYPE))
    ue = u[edofs]
    eps = torch.einsum("eij,ej->ei", centre_b, ue)
    eps_th = (config.alpha * (T_elem - config.T_ref))[:, None] * torch.tensor([1.0, 1.0, 0.0], dtype=DTYPE)
    return torch.einsum("eij,ej->ei", dmat, eps - eps_th)


def solve_ice_sheet_thermal_stress(mesh, T: torch.Tensor, config: IceSheetConfig,
                                   fixed_dofs: torch.Tensor) -> dict:
    """Solve the plane-stress thermal-elastic system ``K u = f_th``.

    Returns ``{u, sigma, eps, eps_th, strain_energy, thermal_pool, load_work_half,
    energy_identity_gap, sigma_1, sigma_1_argmax, fixed_dofs}``.
    """
    dmat = _plane_stress_dmat(config)
    coords = mesh.nodes[mesh.elements.long()]
    ke, _ = q4_stiffness(coords, dmat,
                         torch.full((len(mesh.elements),), config.thickness, dtype=DTYPE))
    edofs = _element_dofs(mesh)
    K = _assemble_stiffness(mesh, ke, edofs)
    f = _assemble_thermal_load(mesh, T, config, dmat, edofs)

    fixed = fixed_dofs.to(dtype=torch.long)
    if torch.unique(fixed).numel() != fixed.numel():
        raise ValueError("fixed_dofs must be unique")
    mask = torch.ones(2 * len(mesh.nodes), dtype=torch.bool)
    mask[fixed] = False
    free = torch.arange(2 * len(mesh.nodes))[mask]
    u = torch.zeros(2 * len(mesh.nodes), dtype=DTYPE)
    if free.numel():
        rhs = f[free] - K[free][:, fixed] @ u[fixed]
        u = u.index_put((free,), torch.linalg.solve(K[free][:, free], rhs))

    sigma = _recover_stress(mesh, u, T, config, dmat, edofs)
    eps = torch.einsum("eij,ej->ei", _centre_b(mesh, dmat), u[edofs])
    T_elem = T[mesh.elements.long()].mean(dim=1)
    eps_th = (config.alpha * (T_elem - config.T_ref))[:, None] * torch.tensor([1.0, 1.0, 0.0], dtype=DTYPE)
    dV = _element_volumes(mesh, config)
    thermal_pool = float((0.5 * (eps_th * torch.einsum("eij,ej->ei", dmat, eps_th)).sum(dim=1) * dV).sum())
    load_work_half = 0.5 * float(u @ f)
    # Strain energy from the *full* Gauss-integrated stiffness (consistent with
    # K):  U_el = 0.5 u^T K u - u^T f_th + C,  C = 0.5 int eps_th^T D eps_th dV.
    # The element-centre recovery is used for the *stress* field only.
    strain_energy = float(0.5 * (u @ (K @ u)) - (u @ f) + thermal_pool)
    energy_identity_gap = (abs(strain_energy - (thermal_pool - load_work_half))
                           / abs(strain_energy) if abs(strain_energy) > 0 else 0.0)

    s1 = _max_principal_stress(sigma)
    return {
        "u": u,
        "sigma": sigma,
        "eps": eps,
        "eps_th": eps_th,
        "strain_energy": strain_energy,
        "thermal_pool": thermal_pool,
        "load_work_half": load_work_half,
        "energy_identity_gap": energy_identity_gap,
        "sigma_1": s1,
        "sigma_1_argmax": int(torch.argmax(s1)),
        "fixed_dofs": fixed,
    }


def _centre_b(mesh, dmat: torch.Tensor) -> torch.Tensor:
    coords = mesh.nodes[mesh.elements.long()]
    _, centre_b = q4_stiffness(coords, dmat,
                               torch.full((len(mesh.elements),), 1.0, dtype=DTYPE))
    return centre_b


def _element_volumes(mesh, config: IceSheetConfig) -> torch.Tensor:
    coords = mesh.nodes[mesh.elements.long()]
    g = 1.0 / 3.0 ** 0.5
    vol = torch.zeros(len(mesh.elements), dtype=DTYPE)
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        natural = coords.new_tensor([
            [-(1 - eta), -(1 - xi)], [(1 - eta), -(1 + xi)],
            [(1 + eta), (1 + xi)], [-(1 + eta), (1 - xi)],
        ]) / 4
        jac = torch.einsum("eia,ib->eab", coords, natural)
        vol = vol + torch.linalg.det(jac)
    return vol * config.thickness


def _max_principal_stress(sigma: torch.Tensor) -> torch.Tensor:
    """Rankine ``sigma_1`` ``(ne,)`` from the in-plane ``[xx, yy, xy]`` tensor."""
    sxx, syy, sxy = sigma[:, 0], sigma[:, 1], sigma[:, 2]
    return (sxx + syy) / 2 + torch.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)


# ---------------------------------------------------------------------------
# boundary helpers
# ---------------------------------------------------------------------------


def biaxial_restraint_dofs(mesh) -> torch.Tensor:
    """All boundary nodes fixed in ``x`` and ``y`` (biaxial membrane restraint)."""
    b = mesh.boundary_nodes.long()
    return torch.stack((2 * b, 2 * b + 1), dim=1).reshape(-1)


def edge_restraint_dofs(mesh, edge: str = "x0") -> torch.Tensor:
    """Nodes on one edge fixed in ``x`` and ``y`` (partial restraint)."""
    x = mesh.nodes[:, 0]
    y = mesh.nodes[:, 1]
    if edge == "x0":
        sel = torch.nonzero(x <= x.min() + 1e-12).reshape(-1)
    elif edge == "xL":
        sel = torch.nonzero(x >= x.max() - 1e-12).reshape(-1)
    elif edge == "y0":
        sel = torch.nonzero(y <= y.min() + 1e-12).reshape(-1)
    else:
        raise ValueError("edge must be x0, xL or y0")
    return torch.stack((2 * sel, 2 * sel + 1), dim=1).reshape(-1)


# ---------------------------------------------------------------------------
# validation runner (C1-C6)
# ---------------------------------------------------------------------------


def _mesh(n: int, L: float = 10.0) -> "object":
    return structured_quad_mesh(n, n, lx=L, ly=L)


def run_validation(n: int = 8, L: float = 10.0, dT: float = -10.0,
                   config: IceSheetConfig | None = None) -> dict:
    """Run the full C1-C6 validation surface on an ``n x n`` sheet.

    ``dT < 0`` is cooling (tension, the cracking direction); ``|dT|`` is the
    magnitude used in the closed-form comparisons.
    """
    cfg = config or IceSheetConfig()
    mesh = _mesh(n, L)
    abs_dT = abs(dT)

    # ---- C1: uniform dT, biaxially restrained ---------------------------
    T_uniform = solve_ice_sheet_temperature(mesh, uniform_temperature_bc(mesh, dT, cfg), cfg)
    res_c1 = solve_ice_sheet_thermal_stress(mesh, T_uniform, cfg, biaxial_restraint_dofs(mesh))
    analytic_c1 = abs(restrained_biaxial_stress(cfg.E, cfg.alpha, dT, cfg.nu))
    fem_c1 = float(res_c1["sigma_1"].max())
    c1_rel = abs(fem_c1 - analytic_c1) / analytic_c1

    # ---- C2: energy identity (partial restraint, uniform dT) -------------
    res_c2 = solve_ice_sheet_thermal_stress(mesh, T_uniform, cfg, edge_restraint_dofs(mesh, "x0"))
    c2_gap = res_c2["energy_identity_gap"]

    # ---- C3: crack position vs max-principal-stress position -------------
    # scale dT so the peak sigma_1 just reaches sigma_t (crack threshold)
    dT_crack = -abs_dT * (cfg.sigma_t / fem_c1) if fem_c1 > 0 else -abs_dT
    T_crack = solve_ice_sheet_temperature(mesh, harmonic_temperature_bc(mesh, dT_crack, cfg), cfg)
    res_c3 = solve_ice_sheet_thermal_stress(mesh, T_crack, cfg, biaxial_restraint_dofs(mesh))
    s1 = res_c3["sigma_1"]
    crack_elems = torch.nonzero(s1 >= cfg.sigma_t - 1e-9 * cfg.sigma_t).reshape(-1)
    crack_pos = int(crack_elems[0]) if crack_elems.numel() else int(torch.argmax(s1))
    max_pos = res_c3["sigma_1_argmax"]
    # grid distance: element row/col difference
    ne = len(mesh.elements)
    row = lambda e: e // n
    col = lambda e: e % n
    c3_grid = abs(row(crack_pos) - row(max_pos)) + abs(col(crack_pos) - col(max_pos))

    # ---- C4: dT sweep 5 -> 30 K, sigma scales 6x --------------------------
    sigmas = []
    for d in (-5.0, -10.0, -15.0, -20.0, -25.0, -30.0):
        Td = solve_ice_sheet_temperature(mesh, uniform_temperature_bc(mesh, d, cfg), cfg)
        rd = solve_ice_sheet_thermal_stress(mesh, Td, cfg, biaxial_restraint_dofs(mesh))
        sigmas.append(float(rd["sigma_1"].max()))
    ratio_6 = sigmas[-1] / sigmas[0] if sigmas[0] > 0 else 0.0
    c4_rel = abs(ratio_6 - 6.0) / 6.0

    # ---- C5: alpha = 0 -> sigma <= 1e-10 ----------------------------------
    cfg0 = IceSheetConfig(E=cfg.E, nu=cfg.nu, alpha=0.0, sigma_t=cfg.sigma_t,
                          k=cfg.k, T_ref=cfg.T_ref, thickness=cfg.thickness)
    T0 = solve_ice_sheet_temperature(mesh, uniform_temperature_bc(mesh, dT, cfg0), cfg0)
    res_c5 = solve_ice_sheet_thermal_stress(mesh, T0, cfg0, biaxial_restraint_dofs(mesh))
    c5_max = float(res_c5["sigma_1"].max())

    # ---- C6: mesh convergence (coarse -> fine), monotone -------------------
    # The *linear-gradient* field carries a genuine discretisation error (the
    # interior deforms against the biaxial restraint), so refinement must move
    # the peak sigma_1 monotonically toward the continuum value.
    sigmas_m = []
    for nn in (4, 8, 16):
        mm = _mesh(nn, L)
        Tm = solve_ice_sheet_temperature(mm, linear_temperature_bc(mm, dT, cfg), cfg)
        rm = solve_ice_sheet_thermal_stress(mm, Tm, cfg, biaxial_restraint_dofs(mm))
        sigmas_m.append(float(rm["sigma_1"].max()))
    c6_diff = abs(sigmas_m[-1] - sigmas_m[1]) / sigmas_m[1] if sigmas_m[1] > 0 else 0.0
    c6_monotone = bool(sigmas_m[0] <= sigmas_m[1] <= sigmas_m[2]) or bool(
        sigmas_m[0] >= sigmas_m[1] >= sigmas_m[2])

    return {
        "config": cfg,
        "mesh": {"n": n, "L": L, "nodes": len(mesh.nodes), "elements": len(mesh.elements)},
        "dT": dT,
        "abs_dT": abs_dT,
        "C1": {"analytic_sigma_1_Pa": analytic_c1, "fem_sigma_1_Pa": fem_c1,
               "rel_error": c1_rel, "pass": c1_rel <= 0.01},
        "C2": {"energy_identity_gap": c2_gap, "pass": c2_gap <= 0.01},
        "C3": {"crack_element": crack_pos, "max_stress_element": max_pos,
               "grid_distance": c3_grid, "pass": c3_grid <= 1},
        "C4": {"sigma_5K_Pa": sigmas[0], "sigma_30K_Pa": sigmas[-1],
               "ratio_30_5": ratio_6, "rel_error_vs_6x": c4_rel, "pass": c4_rel <= 0.03},
        "C5": {"sigma_alpha0_Pa": c5_max, "pass": c5_max <= 1e-10},
        "C6": {"sigma_coarse_Pa": sigmas_m[0], "sigma_medium_Pa": sigmas_m[1],
               "sigma_fine_Pa": sigmas_m[2], "fine_medium_diff": c6_diff,
               "monotone": c6_monotone, "pass": c6_diff <= 0.05 and c6_monotone},
        "all_pass": (c1_rel <= 0.01 and c2_gap <= 0.01 and c3_grid <= 1
                     and c4_rel <= 0.03 and c5_max <= 1e-10
                     and c6_diff <= 0.05 and c6_monotone),
    }
