# TensorFEM

**Tensor ecosystem vision and boundary contract:** [AI-era ecosystem vision](https://github.com/cxs503/TensorPlatform/blob/main/docs/architecture/TENSOR_ECOSYSTEM_AI_ERA_VISION.md). Read this before adding cross-project features.
**Project charter:** [TensorFEM — finite-element solver charter](docs/PROJECT_CHARTER.md) — ownership, non-goals, integration contract, and quality gates.

TensorFEM is a verification-first finite-element toolkit built on PyTorch for
engineering analysis, inverse problems, design optimization, and AI-assisted
digital twins. Stable capabilities are admitted only with executable
analytical or recognized benchmark evidence.

**System-wide overview:** [Tensor Ecosystem System Overview](https://github.com/cxs503/TensorPhysics/blob/main/docs/SYSTEM_OVERVIEW.md) — architecture, repository boundaries, shared contracts, end-to-end workflow and icebreaker application roadmap.


## Ship–ice–water coupling · Ice bending and hull stress

**TensorFEM computes how the cracked ice sheet bends and where the hull carries the load.** In this TensorShip run, MT Uikku enters 0.55 m landfast ice at an initial 2 m/s. TensorDEM supplies contact loads and updates broken bonds. TensorFVM supplies water pressure. Structural deflections in turn change contact gaps and displaced volume.

![MT Uikku icebreaking simulation with synchronized ice bending, hull membrane stress, broken bonds and water elevation](https://raw.githubusercontent.com/cxs503/TensorDEM/e44d958d65d1a7929961a0b7bf1ea9ab7fef13d0/docs/media/tensorship-ice.gif)

Watch the hull stress map as the bow loads the ice. The peak hull membrane stress in the full time history was **23.09 MPa at 7.845 s**. The 20 s replay samples a 10 s CPU simulation and slows down contact and floe rotation. This research case is sensitive to time step and boundary conditions and has no full-scale calibration.

[Cracked sheet](web/cpu/sheet.mjs) · [Hull shell](web/cpu/shell.mjs) · [Shell verification tests](web/cpu/shell.test.mjs)

## Role as a programmable scientific instrument

Within the Agent-first science factory, TensorFEM is the **specialist finite-element instrument** for structural mechanics and body-fitted flow research. It owns discretization, mechanics kernels, and solver-specific verification. TensorPhysics coordinates research workflows and coupling; TensorPlatform manages governed artifacts, datasets, lineage, and research records.

Agents may propose parameters and experiments, but accepted evidence must come from reproducible runs and independent checks. Analytical solutions, recognized benchmarks, mesh sensitivity, and clearly stated model limitations remain part of the solver contract. A successful run or coupled fixture alone does not qualify an engineering prediction.

**Architecture:** [Science Factory Architecture](https://github.com/cxs503/TensorPhysics/blob/main/docs/SCIENCE_FACTORY_ARCHITECTURE.md) · [System Overview](https://github.com/cxs503/TensorPhysics/blob/main/docs/SYSTEM_OVERVIEW.md)

## Role in the Tensor ecosystem

TensorFEM is the specialist **finite-element and structural mechanics solver**. It owns structural and incompressible-flow discretization, mechanics kernels, and solver-specific verification. TensorPhysics coordinates it with TensorDEM, TensorLBM, and TensorFVM through explicit workflow and field-exchange contracts; TensorPlatform provides shared data, experiment, and model services.

For the icebreaker workflow, FEM can represent hull/structure response and support structural loads, while DEM represents particulate ice, bonds, contact, and fracture. Coupling must document units, sign conventions, geometry mapping, time advancement, conservation, and acceptance criteria. A runnable coupled fixture demonstrates interface behavior, not automatically a validated physical prediction.

## Body-fitted incompressible flow

The [flow module](docs/flow.md) adds PyTorch Q2/Q1 Navier–Stokes elements,
implicit gradients, transient ALE motion, and two-way coupling to a flexible
panel. It is an experimental solver with separate verification cases. The
existing FSI3D ice prototype and benchmark registry retain their own status.

## Published benchmark report scope

`tensorfem verify` requires both numerical tolerances and complete, unique
evidence classifications; unknown/missing checks fail the command. The
`discretized` class includes non-FEM methods and is not an FE coverage count.
The separate [FSI3D ice prototype is blocked](docs/fsi3d-quarantine.md): it cannot
produce coupled simulation or conservation evidence. The SUBOFF cases below
retain their own stated scope and limitations.

The registry contains scalar checks; it does not certify complete stress fields or research reports. Three independent linear cases now have revalidated displacement/stress fields, three mesh levels, and complete Markdown/HTML/PDF/Word reports. Beam stress qualification is limited to the declared sampling region and model. TensorFEM remains below the 1.0 gate. See [benchmark qualification status and downloads](docs/benchmark-qualification-status.md).

## Fresh-water freezing at a cold plane

The [enthalpy-based LINE2 solver](src/tensorfem/freezing_layer.py) tracks temperature,
ice mass fraction and heat removed per unit area. In a 2 mm layer initially at
0 °C with one face held at −20 °C, the 16-cell result at 2 s is 0.70985 mm of ice.
The one-phase Stefan similarity solution gives 0.71139 mm. This thermal check
uses fixed geometry and unit area. The [verification tests](tests/test_freezing_layer.py)
also cover heat balance and latent heat at the melting point.

```python
from tensorfem.freezing_layer import freeze_layer

layer = freeze_layer(cells=16, depth=0.002, end_s=2, plate_c=-20)
print(layer.history[-1]["front_m"])
```

## Experimental SUBOFF upward ice impact

An artificial SUBOFF bare-hull steel shell can collide upward with independently
meshed ice tiles joined by irreversible cohesive seams. The case reuses exported
TensorLBM CAD geometry and records physical mass, contact action/reaction,
fracture work, energy and support impulse. It is an initial dry-impact research
demonstration with unqualified physical accuracy and retained mesh/contact
sensitivities. See the [case report](docs/benchmarks/tutorials/suboff_upward_ice_collision.md).

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python examples/suboff_upward_ice_collision.py
```

The appended model adds a welded equivalent sail and four tail fins. Configurable
ice supports thickness maps, open water, prescribed cracks, elastic/cohesive
modes, free/supported boundaries, clipped hydrostatic buoyancy, declared water
added mass and drag, and fragment mass/connectivity diagnostics. Six saved runs
pass conservation and applicability checks. Mesh sensitivity still exceeds 3%;
physical breaking-ice accuracy remains unqualified. See the
[appended SUBOFF and ice report](docs/benchmarks/tutorials/suboff_appended_ice_simulation.md).

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python examples/suboff_appended_ice_simulation.py
```

## Multiphysics development

The coordinated FEM/LBM/DEM/FVM foundation now includes conservative shell-surface
exchange and a vehicle-only load receiver, an actual 2-D LBM–DEM exchange fixture,
complete DEM restart/accounting, and independent SI fluid-channel evidence.
The joint fixture uses slipping point coupling in periodic single-phase liquid;
particle sensitivity still fails, and physical icebreaking accuracy is unqualified.
See [development status and reproduction](docs/multiphysics-development-status.md)
and the [FEM surface interface](docs/surface-coupling-interface.md).

## Capability maturity (v0.45)

| Capability | Maturity | Verification |
|---|---|---|
| 2-D truss, frame, CST/Q4 and Timoshenko beam | stable | analytical solutions, patch tests and Cook membrane |
| modal, buckling, implicit and explicit dynamics | stable | beam/column/SDOF references and stability gates |
| TET4, HEX8, B-bar HEX8, TET10 and HEX20 solids | stable | affine patches, locking, distortion, modal and cantilever cases |
| sparse COO/CSR, CG/GMRES, Jacobi, multi-RHS, Dirichlet and MPC | stable core | dense equivalence, ill-conditioned/indefinite systems and independent 100k-DOF performance test |
| additive-Schwarz domain decomposition | stable prototype | partition-independent coupled solves and 100k/1M topology benchmarks |
| non-diagonal structural-grid sparse benchmark | stable verification utility | exact discrete modes, dense cross-check and one-million-DOF run |
| model database and Abaqus INP/Gmsh/VTK/HDF5 adapters | stable core | parser round trips and INP-to-solver-to-VTK workflow |
| Gmsh v2/v4 mesh diagnostics and conversion | stable core | Jacobian, quality, topology and metadata fail-closed tests |
| adaptive nonlinear load steps, restart and plastic-contact coupling | stable core | finite-strain, elastoplastic/contact closed forms and rollback tests |
| spatial bar geometric-plastic-contact coupling | stable benchmark | independent force-law reference, rollback and restart checks |
| TET4 J2 elastoplasticity | stable kernel | global uniaxial loading/unloading and consistent tangent |
| multi-element small-strain TET4 J2 paths | stable core | 12-element loading/unloading, restart and rollback verification |
| total-Lagrangian TET4 hyperelasticity | stable core | 50% extension, finite-rotation objectivity, exact tangent and restart |
| steady/transient thermal and sequential thermoelasticity | stable | conduction, convection, decay and thermal expansion references |
| plate, flat shell, finite-sliding 2-D/3-D contact and cohesive formulations | stable kernels | patch, energy, complementarity, friction and fracture-energy checks |
| low-order surface contact | stable kernel | TRI3/QUAD4 tributary integration, resultant balance and topology gates |
| cylindrical shell research formulation | experimental | global nonlinear Newton/line search/restart works; wider nonlinear shell benchmarks remain |
| axisymmetric deformable Hertz model | qualified benchmark | deformable Q4 half-space pressure, load, radius, peak pressure and overlap converge below 3% at 48x48; rigid indenter and axisymmetric scope only |
| multiplicative finite-strain J2 plasticity | stable prototype | objectivity, isochoric flow, dissipation, coaxial reference and restart gates |
| low-order frictionless Mortar contact | stable prototype | force/moment patch, master-slave symmetry and nonmatching convergence |
| Pinched Cylinder shell benchmark | qualified evidence | MacNeal-Harder 12x12 error 0.985%; shell family remains experimental |
| general nonproportional finite plasticity/self-contact | experimental | broader path benchmarks and full contact solve remain |
| adaptive nonproportional finite J2 integration | stable prototype | independent 400-substep reference, path dependence and restart gates |
| frictional Mortar and self-contact force update | stable prototype | Coulomb return, rollback, dissipation, force and moment balance |
| Hemispherical Shell with 18-degree hole | qualified evidence | corrected MacNeal-Harder 24x24 response error 2.473%; stress accuracy pending |
| global adaptive cyclic finite plasticity | stable prototype | multi-TET Newton, 500-substep reference, rollback and restart |
| vertex-triangle continuous collision detection | stable foundation | analytical TOI, no-tunnelling, impulse conservation and pair history |
| general nonlinear doubly-curved shell | experimental solver | objective energy/tangent, multi-element Newton and mesh convergence gates |
| AD finite-plasticity tangent | stable prototype | Richardson agreement 2.06e-10 and measured 6.75x speedup |
| edge-edge CCD and Coulomb impact | stable foundation | analytical TOI, deterministic broad phase, momentum and energy gates |
| large-rotation pure-bending shell | qualified evidence | 4x1 tip error 0.645% and moment error 2.56e-7 |
| local implicit finite-plasticity tangent | stable qualified kernel | dual-oracle error below 3%, near-repeated spectrum gate and 16.6x reference speedup |
| multi-contact complementarity impulses | stable foundation | PGS nonpenetration, complementarity, friction-cone and energy gates |
| Crisfield arc-length continuation | stable algorithm | analytical von Mises arch limit load error 0.0255% and restart verification |
| hybrid implicit/AD plastic tangent | stable strategy | implicit below 1% evidence gate; automatic AD fallback outside qualification domain |
| rigid contact graph with rotational inertia | stable foundation | conservation gates, deterministic islands and 1000-constraint benchmark |
| public ring-load snap-through shell | blocked qualification | missing tabulated oracle/material data and follower-load tangent; audit fails closed |
| global hybrid-tangent cyclic plasticity | stable prototype | per-point strategy, rollback/restart and about 24.5x path reduction on integration test |
| colored vectorized contact graph | stable foundation | serial agreement, conservation and 1024-constraint deterministic benchmark |
| follower shell pressure/load tangent | stable kernel | analytical resultant, rotational covariance and tangent error 3.02e-10 |
| taped adaptive-substep plastic tangent | stable prototype | 42 accepted updates, Richardson error 2.38e-10 and explicit retape gate |
| colored frictional contact graph | stable foundation | serial agreement, friction-cone/energy gates and 1024-constraint benchmark |
| contact-island worker scheduling | stable CPU foundation | deterministic 1/2/4-worker results, serialization and failure propagation |
| multi-GPU contact execution | planned/unqualified | current host reports no CUDA devices; no multi-GPU claim |
| Model-Step-Job-Result workflow | stable case workflow | deterministic IDs, state, replay/restart, checksums and failure records |
| hemisphere post-processing | stable case workflow | JSON/VTK/Markdown, probes, paths, extrema, reactions and balance gates |
| versioned benchmark evidence | stable infrastructure | schema, DOI, hashes, tamper detection, quick/full tiers and drift comparison |
| general engineering project workflow | stable initial schema | safe static dispatch for three shell cases, replay and diagnostics |
| ResultDB | stable core | field checksums, chunked HDF5 round trip, lazy subset queries and no-h5py fallback |
| classical shell evidence suite | stable verification suite | four sourced cases, 19 meshes, quick/full tiers and suite drift hash |
| arbitrary-mesh project schema | stable initial subset | safe truss/TET4/HEX8 structural and LINE2/Q4 thermal JSON projects with deterministic jobs |
| multistep execution | stable initial subset | linear, thermal, modal and sequential thermoelastic steps with resume |
| ResultDB v2 | stable core | multistep/multiframe/IP fields, histories, lazy queries and atomic HDF5 publication |
| engineering case packages | stable examples | pressurized component, thin-wall panel and stopped connector with checkpoints, ResultDB, VTK and reports |
| public API and release gates | stable infrastructure | versioned 397-symbol manifest, drift audit, executable release logs and offline wheel/sdist installation smoke test |
| ship structural screening | stable benchmarks | hull-girder longitudinal bending and equivalent-orthotropic stiffened-panel analytical checks |
| box-barge hydrostatics | stable initial subset | displacement, KB/BM/KM/GM and small-angle restoring moment for intact rectangular hulls |
| marine environmental loads | stable initial subset | Airy-wave/Morison pile actions and audited TensorLBM-to-TensorFEM nodal force histories |
| marine qualification matrix | stable verification suite | 35 registered nonzero-reference quantities plus mesh/integration convergence and balance gates |
| TensorFEM-only marine structural gate | stable verification view | 15 scalar references and four DOI-traceable shell cases; TensorLBM/CFD excluded |
| marine buckling, section ultimate and fatigue primitives | qualified prototypes | Navier plate buckling, rectangular section yielding, hot-spot/S-N/Miner hand-oracle gates |
| marine postbuckling, progressive section and spectrum fatigue | qualified prototypes | reduced-order Koiter path, component-section equilibrium, rainflow and Paris-law gates |
| Shell4 buckling and structural integrity post-processing | qualified core/prototypes | real initial-stress Shell4 eigenproblem, ResultDB hotspot/SCL and LEFM gates |
| numerical crack-tip J integral | qualified Mode-I prototype | direct discrete contour integration, plane stress/strain K-J oracle, path-shape independence and quadrature convergence |
| initial imperfection and residual-stress transfer | qualified reduced-order integration | ResultDB v1/v2 ID/coordinate mapping, balance checks, round trip and field-sensitive elastic/plastic strip response |
| Shell4 arc-length residual/tangent integration | qualified integration prototype | real assembled corotational residual and autograd Hessian with equilibrium and step-size gates; no postbuckling claim |
| multi-facet Shell4 transactional state | qualified elastic prototype | measured imperfection in the stress-free reference, accepted generalized section state, exact tangent and rejected-step rollback |
| global finite-sliding contact equilibrium | qualified 2-D prototype | deformable node/polyline current-configuration search, Coulomb history, balanced global residual, algorithmic tangent and rollback |
| unified analysis workflow | stable initial subset | versioned ModelDB/AnalysisPlan, registered structural/thermal steps, deterministic jobs, atomic checkpoint/resume and ResultDB v2 |
| industrial P0 qualification | stable verification view | hashed executable report with explicit unqualified shell-plasticity, general 3-D mortar/self-contact and distributed-solver boundaries |
| layered Shell4 plasticity | qualified small-strain prototype | 2x2 in-plane and through-thickness points, condensed plane-stress J2, residual stress, unloading, tangent and transactional history gates |
| global 3-D surface contact equilibrium | qualified node-TRI3 prototype | current-facet search, barycentric master reactions, Coulomb history, objective motion, force/moment balance and rollback |
| external P0 benchmark contracts | stable evidence governance | qualified Bathe-Bolourchi elastic large rotation; shell snap-through and deformable Hertz FE remain explicitly blocked |
| industrial P0 phase-2 qualification | stable verification view | hashed layered-shell/contact report with finite-rotation plastic postbuckling and general mortar/self-contact kept unqualified |
| finite-rotation layered Shell4 arc integration | qualified integration primitive | corotational small-strain J2 layers, residual stress, imperfections, algorithmic tangent and transactional accept/reject history; not a finite-membrane-strain claim |
| marine panel ultimate-strength FE contract | partial execution evidence | corrected-metric 4x4/8x8 paths pass equilibrium and energy gates, but no refined peak/post-peak matrix or cross-mesh convergence is established |
| industrial P0 phase-3 qualification | stable verification view | hashed executable report qualifies the Shell4 integration primitive and axisymmetric Hertz scope while keeping panel ultimate and general 3-D double-deformable contact blocked |
| shallow-warp layered Shell4 geometry | qualified integration primitive | ordered best-fit midsurface, stress-free warped references, rigid-motion objectivity and explicit deep-fold rejection |
| marine panel qualification execution | stable execution foundation | dimensionless force/displacement scaling, resumable hashed cells and fail-closed timeouts; accepted pre-peak paths exist, but the declared peak/post-peak matrix remains incomplete |
| two-sided 3-D facet contact assembly | stable kernel | reference-area quadrature, deformable slave/master residual, exact active-set tangent, objectivity and force/moment balance; full 3-D Hertz remains blocked |
| deformable-to-deformable 3-D Hertz | blocked qualification | strict three-mesh/domain/pressure/equilibrium contract exists; curved solid coupling and complete convergence evidence remain |
| finite-rotation layered Shell4 consistent tangent | qualified integration primitive | one material integration per element, corotational material/geometric chain rule and directional errors below 4e-9 |
| transactional residual-stress equilibration | qualified panel foundation | initial free residual is relaxed from about 139 kN before continuation, with rollback and deterministic displacement/material-state hashes |
| dimensionally scaled shell arc continuation | qualified panel foundation | thickness-integrated rotation metric, scaled load coordinate, relative force/constraint gates, drilling-gauge exclusion and attempt diagnostics |
| marine panel first-point performance gate | qualified pre-peak foundation | real 2x2/4x4 first points in 3.26/12.89 s with balance near 1e-13; three-point paths pass, peak/post-peak remains blocked |
| matrix-free shell arc continuation | stable experimental solver | transactional finite-difference JVP, GMRES, frozen-tangent/Jacobi/block options and fail-fast initial-equilibrium diagnostics |
| sparse Shell4 tangent assembly | verified storage foundation | connectivity-graph COO tangent matches dense force and directional action; 4x4 storage gate passes, while production sparse throughput remains unqualified |
| normalized augmented arc predictor | verified continuation correction | displacement and scaled-load coordinates share one normalized metric with non-unit-load-scale and branch-direction regression gates |
| resumable panel long-path continuation | stable execution foundation | branch-direction restart, atomic hashed mechanical/energy checkpoints and dynamically extendable targets/checkpoint cadence |
| panel path energy and failure evidence | qualified observer | projected-facet stored energy is force-conjugate; coarse/fine 4x4 residuals pass the 0.025 J gate and show 24.98x second-order reduction, with versioned ledgers preventing stale resume |
| marine panel long-path localization | corrected-metric evidence in progress | 4x4 remains monotone through 600 points and 1.0095 MN; 8x8 first yields at point 638 and reaches 967.73 kN at point 658 with 1.25% yielded integration points, but neither path establishes a peak |
| large panel path scalability | qualified pre-peak foundation | dimensionally consistent 8x8/12x12 paths reach 340/20 points and 580.889/309.197 kN with equilibrium/energy gates passing; neither establishes a refined-mesh peak |
| refined panel peak-window scheduling | verified execution foundation | energy/metric-versioned immutable generations, stale-manifest replay protection and coarse/approach/peak scheduling support 8x8 and 12x12; refined-mesh descending branches remain open |
| panel 4/8/12 mesh-convergence gate | verified fail-closed evaluator | requires explicit peak and post-peak evidence on every mesh and rejects missing data without extrapolation; current status is blocked by 8x8/12x12 paths |
| optional sparse direct/ILU backend | verified internal adapter | fail-closed lazy SciPy integration matches dense 4x4/8x8 correctors, but is slower at current sizes and is not a production-performance claim |
| advisory nonlinear control policy | verified execution foundation | deterministic Newton/rejection/curvature/equilibrium/energy classifications, hashed restart chain and explicit recommendations; automatic solver switching remains disabled |
| marine stiffening and degradation screening | qualified analytical/numerical prototypes | smeared stiffener buckling, uniform-corrosion thickness sensitivity and self-balanced residual-stress first-yield errors remain below 0.08%; discrete tripping, pitting and collapse remain unqualified |
| sparse Shell4 nonlinear path | qualified accuracy route | dense/SuperLU paths match through 80 accepted points and 100% yielded integration points at about 1e-15 physical-history differences; current small case is slower and uses more peak RSS, so no performance claim is made |
| automatic nonlinear step control | experimental opt-in | 20 real panel transactions include four step changes, remain within 0.123% of the fixed path and restart exactly; Newton iterations fall from 66 to 65, with no rejected-step improvement |
| discrete stiffener and nonuniform corrosion screening | qualified reduced-order prototypes | explicit compatible line stiffeners match an independent Ritz oracle; smooth corrosion converges below 3%, while tripping, welds, isolated pits and collapse remain out of scope |
| stiffener instability and local-pit screening | qualified reduced-order prototypes | finite-difference lateral-torsional buckling converges to 0.0518% and sharp circular-pit area to 0.139%; coupled nonlinear panel collapse remains out of scope |
| arc-length backtracking line search | qualified opt-in strategy | a difficult von Mises arch step changes from one rejection to acceptance at alpha=0.5, matches the high-iteration reference below 1e-12 and restarts consistently |
| double-deformable 3-D contact | qualified planar prototype | a two-compliant-body global Newton solve matches the series-compliance oracle, force/moment balance, objectivity, interchange and rollback gates; general curved/mortar/frictional contact remains open |
| ILU-GMRES Shell4 path | qualified storage route | 12x12 error is 4.07e-5 and matrix/factor storage is 22.3% below SuperLU and 67.3% below dense; current runtime is not faster |
| Shell4 arc backtracking | qualified opt-in strategy | a yielding finite-rotation Shell4 step rejected by fixed Newton converges in 13 iterations with line search and stays within 1% of a strict reference, with transactional history and restart gates |
| double-deformable surface contact | qualified planar matched prototype | matching QUAD4 mortar points converge from 2.436% to 0.360% error with balance, objectivity, interchange and rollback gates; curved/nonmatching/frictional contact remains open |
| native ILU-GMRES scaling | qualified storage prototype | 20x20/2544-DOF error is 3.04e-5 and storage is 9.286 MB versus 12.652 MB SuperLU and 51.775 MB dense; assembly consumes over 99% of measured time |
| TensorFEM 1.0 readiness contract | stable governance | fail-closed hashed gates require difficult-shell robustness, general surface contact, at least 10k Shell4 sparse DOFs, release quality and explicit 4/8/12 peak/post-peak convergence |
| panel solver-strategy migration | qualified execution infrastructure | fixed-Newton generation 658 migrates without mechanical or energy changes to an immutable backtracking identity; 8x8 point 659 then accepts in three Newton iterations with all gates passing |
| nonmatching double-deformable surface contact | qualified planar prototype | 1/2, 2/3 and 3/4 QUAD4 grids converge from 5.173% to 0.1515%, with full-solve interchange error 0.564%; curved and frictional contact remains open |
| 10k-DOF Shell4 sparse qualification | qualified storage scale | 42x42/10882 active DOFs achieves 1.33e-6 solution error and 1.34e-10 residual using 87.65 MB versus 105.54 MB SuperLU and 947.34 MB dense |
| immutable panel generation scheduler | qualified execution infrastructure | SHA-chained one-point generations advance 8x8 to point 680/1.0111 MN and 12x12 to point 30/414.48 kN with all equilibrium and energy gates passing; both paths remain monotone |
| analytic elastic Shell4 material tangent | qualified performance path | conservative elastic use with automatic numerical fallback near yield cuts assembly time 31-34% and a real 8x8 first point 27.9%, while an 80-point yielded path remains physically equivalent |
| curved nonmatching two-pass contact | experimental fail-closed subset | symmetric bidirectional Mortar residual/tangent and a fast curved smoke gate are implemented; 4/5 one-pass oracle brackets are below 1.75%, but the full two-pass qualification remains opt-in and incomplete |
| frictional Mortar consistent assembly and curved path | qualified bounded prototype | planar tangent/action, balance, objectivity, rollback and one curved nonmatching stick-slip path pass; the slow curved two-pass qualification fails closed and general surface contact remains blocked |
| 10k-active-DOF Shell4 sparse release gate | qualified memory route | 42x42/10,882-active-DOF true residual and error pass with 16.9% lower storage than SuperLU and hash-verified reports; `performance_claim=memory_only` because SuperLU remains faster |
| finite-strain double-deformable friction | qualified bounded prototype | matching and curved nonmatching two-pass paths pass balance, positive-Jacobian, Coulomb, dissipation, interchange and transactional rollback gates; self-contact, impact and production segmentation remain excluded |
| generation-scheduled panel readiness | stable evidence adapter | SHA-chained attempts use separate committed/attempt heads so a failed wall-time attempt cannot replace the last valid checkpoint; 4/8/12 peak/post-peak convergence remains incomplete and no v1 readiness is claimed |
| executable v1 evidence aggregation | stable governance | independently hashed nonlinear-Shell4, sparse, contact, panel and release artifacts are schema/log verified; missing or forged evidence fails closed |
| general double-deformable surface contact composite | blocked qualification | bounded frictional subsets are available, but the full composite still awaits deformable-to-deformable Hertz evidence; no general-contact or v1 claim is made |
| general self-contact, mortar contact and crack growth | experimental/planned | not advertised as stable |
| distributed sparse solvers and production CAD meshing | planned | not implemented |

The formal registry is fail-closed: each scalar entry records its source,
computed and reference values, relative error and tolerance. Passing requires
`error < tolerance <= 3%`. Zero-reference invariants and large performance
tests remain in the specialist test suite rather than being misrepresented as
relative-error benchmarks.

## Install and verify

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
tensorfem verify --output benchmark-evidence.json
tensorfem capabilities
pytest
```

The default registry is deliberately lightweight. Large sparse throughput,
mesh convergence, negative/fail-closed cases and experimental formulations are
covered independently under `tests/` and documented under `docs/`.

## Runnable tutorial

New to the solver? Start with the self-checking walkthrough of the full analysis
loop — mesh gate, assembly, solve, field verification, refinement study, modal
cross-check — at
[the typical static workflow tutorial](docs/tutorials/typical-static-workflow.md).
Every code block in it is executed by `tests/test_tutorial_static_workflow.py`,
and the numbers it documents are compared against the solver output.

## Minimal static example

```python
from tensorfem.benchmarks import single_bar
from tensorfem import solve_linear_static

model, analytical_displacement = single_bar()
result = solve_linear_static(model)
print(result.displacement, result.axial_stress)
```

## Industrial data path

The solver-neutral `ModelDB` stores nodes, element blocks, sets, materials,
sections, boundary conditions, loads, steps, and output requests. Current
adapters support a qualified subset of Abaqus INP and Gmsh v2 ASCII input,
legacy VTK output, and optional HDF5 results. Unsupported records fail clearly;
format support should not be interpreted as full compatibility with the
corresponding commercial products.

## Scope and verification policy

TensorFEM is under active development and is not a substitute for engineering
judgement or code-required certification. Validation contracts, sources and
known limitations are recorded under `docs/`. The curved-shell implementation
is explicitly experimental until its recognized benchmark errors are below
the project threshold.

### Additional field benchmark reports

- [3-D thick sphere pressure / Lamé exact fields](docs/benchmarks/tutorials/sphere_pressure_full.md).
- [Mindlin plate / exact displacement, moment, shear and bending stress](docs/benchmarks/tutorials/mindlin_navier_full.md).
- [Cook membrane / corrected midpoint response; stress accuracy pending](docs/benchmarks/tutorials/cook_membrane_full.md).
- [18-degree-hole hemisphere / corrected response convergence and drilling sensitivity](docs/benchmarks/tutorials/hemisphere_hole_full.md).

Each report has HTML, PDF and Word exports in `docs/benchmarks/tutorials/exports`.
Rebuild with `scripts/rebuild_additional_benchmarks.py`; reproduce and check
fields/exports with `scripts/validate_additional_benchmark_reports.py`.

The next coupling iteration adds [recorded LBM–DEM hull-load replay](docs/recorded-hull-replay.md), with conservative wrench transfer and independently audited linear shell response. Physical wet icebreaking remains unqualified.

[Location-preserving point-force exchange](docs/point-load-exchange.md) retains application-point moments and returns work-conjugate velocities; its actual marker-force fixture remains an interface verification with no fluid motion feedback.

[Actual rigid fluid feedback](docs/live-rigid-feedback.md) includes raw restart and motion evidence; time/EOS sensitivity and energy passivity fail.

[Energy-budget gate and atomic rollback](docs/passive-rigid-feedback.md) detects density-energy growth at the first real node conversion; rejected runs remain incomplete and unqualified.

[Actual FVM pressure/viscous wall-force exchange](docs/fvm-wall-exchange.md) preserves force points, moments and virtual work; one-way interface verification, no flexible response or feedback.

## Tensor ecosystem integration

This repository's role, interface boundaries, data-exchange requirements and recommended integration path are documented in [Ecosystem Integration](docs/ecosystem-integration.md).

### Transient flexible strip for SPH coupling

`tensorfem.dynamic_strip.DynamicStrip2D` advances a clamped, large-rotation
Euler–Bernoulli strip under integrated two-component interface forces. The
coupling stations use material distance from the clamp in metres. The strip
returns their current positions and velocities and uses the transpose of the
same shape matrix to distribute their loads. The unit-span planar model uses
plane-stress beam stiffness, lumped inertia and explicit structural substeps.
The experimental SPHERIC Test 19 water-column driver lives in TensorSPH.

Run `python -m pytest -q tests/test_dynamic_strip.py` to exercise the dry
vibration period, clamping, force transfer, moment and virtual work.
