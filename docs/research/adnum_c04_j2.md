# ADNUM C04 — J2 elastoplasticity: analytic versus local AD tangent

Parent: [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base 340929e596c484be8e3fc87ef1c19013d174972c. Traditional numerical method, no network training.

## Implementation

The existing J2 plane-stress membrane solves sigma_zz=0 with a 3-D radial-return algorithm, then Schur-condenses its consistent tangent. Keep that exact constitutive law, committed state, Newton policy and default analytic backend. The new j2_ad_tangent module uses vmap(jacrev) of the existing stress return at fixed committed state in engineering Voigt coordinates [xx,yy,zz,xy,yz,zx]. Differentiate only the local stress function, not the full iteration or previous load history. The explicit AD selection propagates through plane_stress_return, gauss_response, solve_step, _advance and run_path.

At zero trial deviatoric stress, avoid sqrt(0)'s singular AD derivative by taking the safe inactive branch, without changing the value of the norm or smoothing the yield surface. At yield equality the return map selects the elastic branch: its tangent is branch-specific, not a claim of a unique derivative across the kink. Plastic shear columns use engineering shear; the condensed tangent is the implicit-function derivative of the plane-stress constraint at equilibrium.

## Reproducibility and provenance

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_adnum_c04.py
python examples/adnum_c04.py --patch-size 1 --output c04_part1.json
python examples/adnum_c04.py --skip-material --patch-size 2 --output c04_part2.json
python examples/adnum_c04.py --skip-material --patch-size 4 --output c04_part3.json
base64 -d docs/research/adnum_c04_cpu_evidence.json.gz.b64 | gzip -d > c04_original.json
```

The local original run was an isolated source replay of selected J2 plane-stress material, Q4 assembly and solve_step excerpts with the proposed adapter. Full checkout unavailable due to network DNS; not full-package CI. The new tangent module, tests and benchmark were executed locally and remote blobs match local file hashes. run_path/_advance plumbing is proposed but not locally exercised. Raw combined records from the three serial runs are archived losslessly; original JSON SHA256 7b2aadce348ef7f4f57f33ad3dd609d13ceb377f916dfd074f0392383e72cd39. Python 3.13.5, Torch 2.10.0+cpu, Intel Xeon Platinum 8573C, one thread, FP64. One warmup and five measurements per configuration. An initial monolithic run hit the execution timeout before writing JSON; it was discarded and all configurations were repeated in serial smaller invocations, not extrapolated.

## Material-point return mapping

9 targeted tests passed: three hardening values including perfect plasticity and hydrostatic/zero states, three strain scales against condensed directional central difference, closed-form monotone tension and elastic partial unload, and no-AD path with jacrev disabled. 60 measured material return calls.

| Points | Strain scale | Analytic ms | AD ms | AD/analytic |
|---:|---:|---:|---:|---:|
|32|0.0001|0.481|2.973|6.19|
|32|0.008|2.422|11.129|4.59|
|256|0.0001|0.741|3.900|5.27|
|256|0.008|2.301|13.486|5.86|
|2048|0.0001|1.947|10.506|5.39|
|2048|0.008|8.747|38.370|4.39|

Identical local Newton counts (1 elastic, 4 mixed/plastic). Maximum relative condensed tangent difference 1.750e-15; stress 4.981e-16; maximum reported sigma_zz residual 2.322e-10 in stress units. Time includes plane-stress return and Schur condensation, not just Jacobian construction. No universal monotonic scaling or speedup claim.

## Q4 membrane patch path

Unit square and thickness, E=210000, nu=0.3, yield=250, H=2000 (consistent stress units). Affine uniaxial plane stress, eight displacement-controlled load steps to axial strain .012 then two partial unload steps to half peak stress. Reference from independent closed-form alpha=(E eps-sigma_y)/(E+H) when yielded, sigma=sigma_y+H alpha, lateral strain=-nu sigma/E-alpha/2; unload with fixed alpha and slope E. Reaction, displacement, stress and accumulated plastic strain checked at every step; nonnegative incremental plastic work and unchanged committed state checked. Thirty timed full paths, 300 timed increments, in addition to warmup. The benchmark stores one final ten-step history per configuration; every timed patch run executes assertions.

| Q4 elements | Analytic ms | AD ms | AD/analytic |
|---:|---:|---:|---:|
|1|247.218|855.501|3.46|
|4|352.911|1393.072|3.95|
|16|440.274|1761.994|4.00|

Maximum observed stress relative error 1.033e-11, displacement relative error 2.063e-11, normalized equilibrium residual 6.354e-12. Peak stress 271.415094; final partial unload 135.707547; alpha 0.0107075472 unchanged through unloading. All three grids and both backends passed the reference gates. This affine patch checks physical consistency and scale cost, not a non-affine mesh-convergence result. AD did not improve accuracy or speed over the correct analytic baseline; it provides an alternate consistent derivative for more complex material residuals where hand derivation is costly. Timings include the common FE path, including tangent evaluation in trial returns, so do not attribute all overhead to a single operator.

## Remaining research gates

CI/independent full checkout, exact yield-surface directional study, non-proportional and reversal paths, non-affine membrane benchmark, peak CPU RSS, GPU batch timing and memory, and development-cost measurements remain open. No changed original acceptance thresholds, no claim of engineering validity or publication readiness, no GPU figures. Further optimize using branch-aware local derivative reuse and only differentiate the needed blocks, benchmark against this analytic baseline. Do not replace default analytic path before independent qualification.
