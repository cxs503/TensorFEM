# ADNUM R2: reusable element energy differentiation and beam integration

Parent: [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405), [TensorBench R1 #33](https://github.com/cxs503/TensorBench/pull/33). No model training.

## Asset and method
`tensorfem.element_energy_ad.element_energy_response` evaluates a scalar conservative local energy on a batch of elements and returns value, force and optional consistent tangent. The reverse backend uses `grad_and_value` and `jacrev(..., has_aux=True)` to reuse the force evaluation; the forward backend uses forward-over-reverse. A force-only path skips the Hessian; optional element chunking bounds transform batch size, not the full output memory. The caller supplies a smooth torch.func-compatible energy and batched fields. No new constitutive model, finite-element discretization or global nonlinear solver is introduced. Nonconservative or history-dependent residuals require a different consistent linearization.

The existing `tensorfem.beam_large_deflection.solve_corotational_beam` accepts optional `derivative_backend="reverse"|"forward"` and `ad_chunk_size`. Default is unchanged ("legacy"), and assembly, load path, linear solver and convergence rule are unchanged. This is an opt-in production-source candidate, not a new default or a claim of broad engineering qualification.

## Reproduction
```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_element_energy_ad.py tests/test_beam_energy_backend.py
python examples/adnum_element_energy_benchmark.py
```

Local source replay: x86_64 CPU, Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0, FP64. 15 tests passed (18 upstream torch.jit deprecation warnings). The new module and tests were executed locally; the beam solver subset was copied from the patched source and checked for matching length (7926 characters) and FNV-1a checksum ff0fba8f; the unchanged Newton convergence helper was copied from base. The full repository was unavailable for local checkout, so this is isolated integration replay, not full checkout or CI. The original sample record is [adnum_r2_evidence.json](adnum_r2_evidence.json); raw sample values preserved in JSON. Re-run on a full checkout to validate the package/CI. The script records the original replay scope; for a rerun record the actual scope separately.

## Measured results
Three warmups per mode; seven kernel timings and five entire beam-solve timings per configuration; median, milliseconds. 84 timed kernel calls and 45 timed complete solves. Same six local DOFs, energy, FP64 and randomized states for the kernel comparisons.

| Elements | Legacy AD | Fused reverse | Forward-over-reverse | Reverse chunk 64 | Reverse time saving |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.812 | 1.704 | 4.552 | 1.754 | 39.4% |
| 128 | 2.824 | 1.804 | 4.541 | 3.736 | 36.1% |
| 1024 | 3.497 | 2.286 | 5.164 | 28.177 | 34.6% |

All unchunked and chunked reverse forces and tangents equal legacy to the measured norm; forward force equal legacy, max tangent relative difference 1.104e-16. These are same-derivative implementation comparisons, not AD-vs-analytic speedups. The independent analytical quartic tangent and directional FD checks are in the tests.

Complete corotational cantilever: L=1, EA=10000, EI=1, tip force=1, six load steps, original convergence tolerance. Independent inextensible-elastica reference from scipy BVP, theta''=-cos(theta), theta(0)=0, theta'(1)=0; integrated tip deflection 0.3017207737998246. Finite EA gives small model mismatch; do not equate all tip-error reduction with discretization alone.

| Elements | Legacy AD | Fused reverse | Forward-over-reverse | Reverse time saving | Relative tip deflection error |
|---:|---:|---:|---:|---:|---:|
| 4 | 95.901 | 72.443 | 176.787 | 24.5% | 0.1703% |
| 8 | 111.792 | 90.911 | 180.980 | 18.7% | 0.0467% |
| 16 | 120.080 | 69.453 | 172.246 | 42.2% | 0.0165% |

All measured solve outputs converged with 30 Newton iterations; reverse displacement identical, forward maximum absolute displacement difference 5.56e-17. Final normalized residuals below 1e-8 using original convergence policy (not a changed threshold).

## Cost and limitations
The benefit comes from avoiding repeated differentiation work, not increasing the FE approximation order. Forward-over-reverse was slower in all measured cases; chunk size 64 imposed substantial overhead at 1024 elements. No warmed peak memory, GPU, MPI or 3D evidence yet; chunking is not a proven memory reduction. Timing includes runtime noise; repeated samples retained, small CPU cases not a general speedup guarantee. Full repository CI, independent rerun, broader constitutive integration, sparse global assembly and engineering validation remain open. Do not enable the optimized backend by default until independent qualification. R1's analytic/FD baselines remain the cost reference; this is a targeted optimization of existing AD, not a claim that AD wins against analytic derivatives.
