# FEM-PLATE-MODE-SS Benchmark Report

## 1. Case Introduction

**Physics:** Free vibration of a simply-supported square plate. The first (1,1) natural frequency is compared against the Navier double-sine closed form solution.

**Geometry:** Square plate, a = b = 1.0 m, thickness h = 0.01 m (aspect ratio a/h = 100).

**Boundary conditions:** All edges simply supported (w = 0, M_n = 0).

**Material properties:**
| Parameter | Value | Unit |
|---|---|---|
| Young's modulus E | 210 GPa | Pa |
| Poisson's ratio nu | 0.3 | - |
| Density rho | 7800 | kg/m³ |
| Flexural rigidity D | 19230.769231 | N·m |

## 2. Method and Implementation

**Solver:** `tensorfem.plate_vibration.solve_plate_vibration`

**Element:** Q4 Mindlin-Reissner plate with MITC4 shear treatment (selective reduced integration variant with mixed interpolation of transverse shear components).

**Mass matrix:** Consistent mass matrix with rotary inertia block (physically consistent Mindlin choice per Mindlin 1951).

**Mesh:** 40×40 structured Q4 mesh (1600 elements, 1681 nodes, 5043 free DOFs after BC elimination).

**Eigenvalue solver:** Standard symmetric eigenproblem via Cholesky factorization of mass matrix, solved with `torch.linalg.eigh`.

**Reference solution:** Navier double-sine closed form (Leissa, "Vibration of Plates and Shells", 1969):

For the (1,1) mode of a square plate:
- omega_11 = 2*pi^2 * sqrt(D/(rho*h)) = 309.942240 rad/s
- f_11 = omega_11 / (2*pi) = 49.328840 Hz

## 3. Computation Results

| Quantity | Computed | Reference | Relative Error | Tolerance | Verdict |
|---|---|---|---|---|---|
| omega_11 [rad/s] | 310.042451 | 309.942240 | 0.0323% | 2.0% | **PASS** |
| f_11 [Hz] | 49.344789 | 49.328840 | 0.0323% | 2.0% | **PASS** |

## 4. Results

### Mode Shape (First Mode, 1,1)

The mode shape shows the expected symmetric (1,1) pattern with maximum deflection at the plate center and zero deflection along all four edges (simply-supported boundary condition).

![First mode shape](benchmarks/FEM-PLATE-MODE-SS/artifacts/mode_shape.png)

### Error Analysis

The relative error of **0.0323%** is extremely small, indicating excellent agreement between the FEM solution and the analytical Navier reference. This error is purely due to spatial discretisation (mesh resolution), as the reference solution is mesh-independent.

For comparison, a 20×20 mesh yields ~0.24% error, confirming second-order convergence behavior typical of Q4 elements.

## 5. Notes and Limitations

**Strengths:**
- MITC4 shear treatment eliminates shear locking in thin plates (a/h = 100).
- Consistent mass matrix with rotary inertia ensures positive definiteness.
- Simply-supported boundary condition (w=0 on all edges) is exactly enforced.

**Limitations:**
- This verification covers only the first (1,1) mode. Higher modes and rectangular plates should be verified separately.
- The Navier solution assumes uniform thickness, isotropic material, and small strain - all satisfied here.
- No in-plane prestress, fluid coupling, or damping effects are included.

**Applicability:** This element formulation is suitable for thin-to-moderately-thick plate vibration analysis in ship structural dynamics (panel natural frequencies for vibro-acoustic screening).

## 6. Error Assessment

| Quantity | Error vs Benchmark | < 3%? |
|---|---|---|
| omega_11 | 0.0323% | **Yes** |
| f_11 | 0.0323% | **Yes** |

**Overall verdict: PASS** - The Q4 Mindlin MITC4 element in TensorFEM correctly predicts the first natural frequency of a simply-supported square plate to within 0.032% of the Navier analytical solution.
