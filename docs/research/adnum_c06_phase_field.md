# ADNUM C06 — matched AT2 Q4 residual tangents and history-field audit

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base main 67245e91722d855fc4faf5c5b347926a8a3ac38c, original phase_field_fracture.py blob 58ff4231ce98517b6cc22240b3878bc9a6f8bb75. Classical numerical methods only.

## Scope and fixes

Keep existing Q4 plane-strain Amor AT2 weak residual, quadrature, sparse assembly and solver driver. The new phase_field_tangent.element_response is shared by all paths. Batched local 12x12 Jacobians via hand-derived analytic blocks (default), central FD or vmap(jacrev); fixed committed Gauss history. No global dense AD graph. PhaseFieldSolver accepts keyword derivative_backend for all existing assembly call sites. Original defaults and convergence controls retained except correction of two analytic consistency defects.

For the history drive D=max(H,psi+), K_du=integral N g'(d) 1_(psi+>H) sigma+^T B dV. The legacy code multiplied the already-integrated nodal block by a Gauss-point mask. Move mask inside quadrature. For voids, the damage-gradient block Gc*l*integral gradN_a dot gradN_b dV lacked the same keep mask as residual. Apply it. Zero volumetric strain now explicitly chooses the legacy analytic tensile tangent in the shared constitutive split; at psi+=H the existing residual selects inactive history. No smoothing or claim of a unique classical derivative at switches. The history-max residual is not generally the gradient of a single coupled potential, so do not force Hessian symmetry. AD differentiates the actual residual, not an inconsistent energy surrogate.

Local original-versus-corrected audit on mixed-history 3x2 Q4 mesh (seed 42, u=.002*rng.normal, d=.2+.05*rng.normal, H=psi+ times [.5,1.5,.5,1.5]): original Kdu relative difference vs AD .38581521561603527; corrected Kdu 1.94416e-16, corrected full matrix 1.26915e-16. Residual difference exactly zero. All-void control original tangent norm .000631674240157862 despite zero residual; corrected tangent zero. Independent centered directional FD and all-active/all-inactive/mixed, void and tie tests included. Legacy sharp-crack and propagation suite not locally exercised.

## Reproduction and provenance

CPU FP64 one thread; Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, x86_64. Isolated replay of selected existing phase_field_fracture.py excerpts and new module, not full checkout CI (container DNS cannot resolve github.com). New module/test/benchmark/diagnostic blob hashes exactly match local tested files. For selected patched existing code normalized trimmed nonblank/noncomment-line fingerprints matched: assemble 3634/181059b5, PhaseFieldSolver 6119/4e58a9d4, split 748/1711bc91, precompute 1806/308850ee (length/FNV-1a32). This is not a full-file hash match of the extracted module.

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_phase_field_tangent.py
python -m examples.adnum_c06 --output c06_evidence.json
python -m examples.adnum_c06 --cold --skip-local --output c06_cold.json
python -m examples.adnum_c06_diagnostics
```

[Compact measured evidence](adnum_c06_cpu_summary.json) retains all final timing samples rounded to microseconds, statuses, numerical metrics and FD branch sweep. Full raw histories, initial failure logs, pilot paths and local excerpt/patch are in the CPU reproduction archive. 12 final tests passed. Initial tests had 9 pass, 3 fail because unpredicted loading failed uniform-patch and irreversibility gates; no relaxation of those gates. An initial assembly benchmark aborted at FD error gate; final benchmark retains failures and all measured samples.

## Matched assembly costs

One warmup + seven measured assembly calls/config; 63 calls. Mixed history and void element masks. All use same residual and sparse output. Relative Frobenius error checked separately per block against corrected analytic matrix (gate 1e-5), directional FD independently checked in tests.

|Q4 elements|Analytic ms|FD ms|AD ms|FD status|
|---:|---:|---:|---:|---|
|64|2.224|3.437|4.718|PASS|
|256|3.186|10.685|7.818|FAIL|
|1024|7.185|36.612|21.565|FAIL|

All AD block differences <=1.856e-16. At 1024 elements AD cost 3.00x corrected analytic; faster than default FD, but failed FD is not a qualified same-accuracy speed comparator. Same CSR bytes for all at 1024 elements: 961312. No measured peak memory. Default FD h=1e-6 gives max block error .002949/.002970 at 256/1024. At 1024, 88 nonvoid Gauss-point/direction perturbation pairs cross tr(e)=0, no history crossings at this step. h=1e-7 has no switches and max block error 1.1894e-9. At h=1e-5 both volume and history switches occur. 15 actual sensitivity rows archived. Do not infer universal optimal FD step. The separate sweep is post-hoc diagnostics, not a change of solver defaults.

## Independent homogeneous patch, positive and negative paths

Unit square, E=1000, nu=.3, Gc=.001, l=.1, thickness=1, existing k_res=1e-6. All perimeter displacements prescribed u=a*x, interior displacement and all damage DOFs solved. Seven amplitudes .0004,.0008,.0012,.0016,.001,.0005,.0018. Independent uniform branch: psi+=(2K+2mu/3)a^2, H=max psi+, d=2H/(Gc/l+2H), right reaction=[(1-d)^2+k_res](2K+2mu/3)a. No crack propagation claim. Use a shared affine displacement increment predictor in benchmark only, not a production solver change. This deliberately selects the homogeneous branch and is a patch verification, not stability proof. All 45 predicted runs pass (315 increments). Analytic and AD each 5 Newton corrections per trajectory, FD 10. Maximum damage absolute error 3.515e-13, displacement relative error 3.005e-13, reaction relative error 5.756e-13, free residual norm 6.746e-14, observed healing zero. Timing includes setup and post-step reference checks.

|Elements|Analytic ms|FD ms|AD ms|
|---:|---:|---:|---:|
|16|39.653|59.524|72.646|
|64|46.011|94.277|91.687|
|256|73.871|257.268|172.636|

At 256 elements AD 2.34x analytic and 1.49x faster than FD for the full predicted patch path; fewer corrections than FD in this specific path. No generic speedup claim.

All 45 no-predictor attempts fail qualification: 16-element paths reach nonuniform state on final reload (reaction relative error .11499, max damage drop .0072393 despite residual 7.49e-11 for analytic); 64/256-element paths fail Newton at first load. AD does not cure these issues. Nonuniform branch stability/uniqueness is not established. The history-field model and clipping alone do NOT guarantee hard nodal irreversibility; a constrained variational active-set formulation and transactional failure handling are separate follow-ups. Original solver failure policy not changed here. Existing docs' broad no-healing statements should not be extrapolated to this counterexample.

## Remaining work

Full-package CI including legacy fracture and void specimens, independent rerun, strict damage irreversibility/KKT, rollback of failed increments, notched crack path and external fracture reference, full-solve peak memory, GPU/SDAA and manuscript evidence integration remain open. No engineering fracture validation or paper-readiness claim. No model training.
