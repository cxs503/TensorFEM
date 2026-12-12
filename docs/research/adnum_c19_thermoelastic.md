# ADNUM C19 — bidirectional thermoelastic LINE2 coupling, matched analytic/FD/AD tangents

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorFEM main 7d401fb3b42eb523ca8daeb0c48986262487e813. Classical numerical methods only.

## Formulation and asset

Existing thermal.py provides LINE2 conduction and sequential thermoelasticity; this new independent opt-in coupled LINE2 module uses the same standard weak-form conventions, not a replacement or direct invocation of that sequential API. No existing solver/default changes. Unit area, small strain, quasi-static mechanics, homogeneous displacement and temperature-increment endpoints, backward Euler heat equation. Let theta=T-Tref, eps=du/dx, beta=E alpha. The constitutive and energy equations are sigma=E eps-beta theta, c theta_dot+Tref beta eps_dot-d_x(k(theta) theta_x)=Q, with k=k0(1+eta theta²). All material values are synthetic verification-scale parameters, not calibrated material properties. c is heat capacity at fixed strain. Inertia, finite strain, inelastic heat and full nonlinear absolute-temperature thermodynamics are excluded.

element_residual defines a four-DOF weak residual with two-point Gauss integration. element_jacobian returns analytic, central FD or batched local AD (vmap(jacrev)) tangents. All four blocks share one residual and quadrature; no global dense AD matrix. The analytic reciprocal block identity is J_Tu=-(Tref/dt) J_uT^T. Nonlinear conduction includes k' term in J_TT. ThermoelasticLine assembles sparse CSR and solves the same equations by monolithic Newton with backtracking or unrelaxed staggered block Newton sweeps (mechanical then thermal), with unchanged committed input on failure. Common absolute free residual gate 1e-10, max 30 outer corrections/sweeps. The mixed residual norm is appropriate only for the chosen verification scales; no claim of general unit-independent engineering tolerance.

## Independent anchors

Manufactured fields on [0,1]: theta=a(t) sin(2pi x), u=alpha a(t)(1-cos(2pi x))/(2pi), a=.2(1-t). Stress vanishes in the continuum. Independent source Q=(c+Tref E alpha²) theta_t + k(2pi)² theta - 2 k0 eta theta theta_x². Source integrated by 8-point Gauss independently of the residual. Initial FE mechanical equilibrium constructed by integrating the discrete mean-free temperature. At eta=0, zero-source decay is exponential with rate k0(2pi)²/(c+Tref E alpha²). Eight steps to t=.1 for manufactured tests; linear amplitude avoids continuum time truncation of the source derivative. Nodal relative errors are not continuous L2 norms.

Energy audit: multiply discrete mechanical residual by displacement increment and discrete heat residual by dt theta_(n+1)/Tref. Cross terms cancel exactly. Perturbation energy E*=integral(E eps²/2+c theta²/(2 Tref)); BE numerical dissipation has same quadratic form in increments. Then Delta E* + D_BE + dt/Tref integral(k(theta) theta_x²) = external mechanical work + dt/Tref heat-load work. Not an audit of full thermodynamic internal energy. Nonnegative conduction and BE dissipation, independent zero-coupling K/C solve, transactionality and reciprocal blocks are tested.

## Reproduction

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_coupled_thermoelastic_line.py
python -m examples.adnum_c19
python -m examples.adnum_c19_diagnostics
base64 -d docs/research/adnum_c19_cpu_summary.json.gz.b64 | gzip -d > summary.json
```

Local standalone new-module package, not full TensorFEM checkout/CI. AMD EPYC 9V74, x86_64, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, FP64, single thread. Exact new source/test/benchmark/diagnostic Git blobs checked. Original full JSON SHA256 7ab36bc2d10cab8099845023907fb5e623863a7cb78d83f1d6009777b79b8a6f. Decoded compact checked-in summary SHA256 a17391124c6cd53c5da694199d14c5297319c93fe83cc0e8163f54526f95096a. Compact record includes all final measured times rounded to ns, errors, failures, FD sweep and memory. Full histories and initial failed test logs are in local CPU reproduction package. The final benchmark and memory probe executed serially, excluding earlier development timings.

First tests had six FD comparison failures (matrix entry gate rtol=atol=1e-8 with 1e-6 step or directional gate 1e-8 with 1e-7 step). Five-step sweep across six material configurations identified 1e-5 as passing all unchanged gates. Large stiffness and small cross-block terms produce cancellation at too-small steps; larger steps in nonlinear conduction can yield truncation errors. Updated FD default and directional check use 1e-5. Maximum directional relative difference at that step 5.8421e-10; initial failures retained. Final 13/13 tests pass. Do not treat a post-hoc step choice as a preregistered FD accuracy result.

## Actual CPU data

One warmup then five samples per configuration. Local timings only derivative construction, no error-evaluation cost. 45 timed calls, max per-block AD/analytic relative difference 8.095e-17 and FD/analytic 1.068e-9. Compare each block separately to avoid masking thermal error by the larger mechanical diagonal.

|Elements|Analytic ms|FD ms|AD ms|
|---:|---:|---:|---:|
|32|0.110|0.296|1.329|
|256|0.182|0.634|1.516|
|4096|0.872|6.510|4.375|

AD at 4096 is 1.49x faster than FD, still ~5.02x analytic. This is a local full Jacobian comparison, not scalar first-gradient 3x criterion.

Full solve: 3 meshes x 2 alpha values x 4 method combinations x 5 repeats = 120 timed trajectories. 105 pass, 15 fail (all strong-coupling unrelaxed staggered cases left admissible domain). All 90 matched monolithic trajectories pass with 16 Newton corrections; weak staggered 15 pass with 80/80/72 sweeps. The weak coupling ratio Tref E alpha²/c=.125, strong ratio=2. Staggered algorithm is intentionally unrelaxed; no claim all partitioned algorithms fail. Its sweeps each solve two blocks, not equal per-iteration work to monolithic Newton.

|Elements|alpha|Analytic mono ms|FD mono ms|AD mono ms|Analytic staggered ms|
|---:|---:|---:|---:|---:|---:|
|16|.005|21.740|23.722|40.479|122.814|
|32|.005|21.471|24.784|40.100|117.027|
|64|.005|25.443|28.631|47.480|128.637|
|16|.02|23.137|25.052|43.311|FAIL|
|32|.02|23.968|25.928|42.939|FAIL|
|64|.02|24.760|27.503|42.674|FAIL|

Full timing includes setup, quadrature load construction, integration, energy/reference checks. All monolithic backend final-state relative differences <=2.30e-16. All passing method max final-state relative difference vs analytic mono <=6.85e-11, max normalized energy ledger defect 5.077e-11 and max absolute mixed residual 7.20e-11. In strong-coupling AD case nodal relative temperature errors .002322542/.000573686/.000142993 and displacement errors .015181522/.003787818/.000946482 across 16/32/64 elements (approximately second order). Zero-source linear decay (analytic, dt=.1/n) temperature errors .00129158/.00028548/.00005428; combined space/time refinement, not isolated order. No time-step stability claim beyond these tests.

At weak coupling n64, AD monolithic is 2.71x faster than analytic staggered, but analytic monolithic faster still. Strong coupling succeeds for analytic, FD and AD monolithic. The improvement is due to monolithic coupling, not AD intrinsically. AD supplies a consistent alternative tangent without handwritten coupling blocks.

## RSS

Separate independent Linux processes, 3 small warmup calls, target input allocated before baseline, one probe per configuration. At 32768 elements incremental RSS analytic/FD/AD 17.75/40.352/32.734 MiB; absolute peak 273.887/296.605/346.926 MiB. All output tangents 4 MiB. AD incremental RSS lower than FD but total peak largest. Not full solve memory or steady-state allocator measurements.

## Limits

New solver is a standalone, reusable TensorFEM module; integration with existing ThermalModel, TensorPhysics workflow and larger-dimensional elements pending. Full-package CI, independent rerun, alternative relaxed/Aitken staggered comparison, mechanical inertia, general boundaries, full-solve memory, GPU/SDAA and developer-cost evidence remain open. No scientific engineering qualification, experimental validation or paper-ready claim. No network training.
