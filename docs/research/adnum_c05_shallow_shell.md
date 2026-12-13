# ADNUM C05 — nonlinear shallow cylindrical shell strip, paired Hessian backends

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorFEM main 2346ecd0755476f3412bdd4087bc6ab4cf821111. Classical numerical methods only.

## Scope and formulation

A new opt-in unit-width axisymmetric shallow cylindrical strip with nu=0, simply supported radial ends, prescribed axial shortening Delta. Donnell-type bending and hoop membrane stiffness, axial displacement analytically condensed. It is NOT the general finite-rotation Shell4 or an experimental snap-through qualification. Existing production shell and plate APIs unchanged. Reuse public hermite_cubic_1d from plate_buckling_hermite, exact four-point Gauss integration of Hermite matrices K (bending plus hoop) and G (slope gradient). A=Et, D=Et^3/12, curvature c=1/R. In the free radial DOFs q, energy U=q^T K q/2 + A/(2L)*(q^T G q/2-Delta)^2. With g=Gq and n=A/L*(q^T G q/2-Delta), force=Kq+n*g; tangent=K+n*G+(A/L)*g*g^T. Analytic exact low-rank formula, central FD of the force and reverse-over-reverse AD of the identical scalar energy. All paths return dense Hessians and use the same Newton/backtracking, absolute residual gate 1e-10, stability gate minimum Hessian eigenvalue >0 on free coordinates, and default analytic backend. The sign of an eigenvalue is meaningful under the chosen scaling; magnitudes mix displacement and slope coordinates. No global stability or uniqueness claim.

Independent continuous simply-supported sine modes: N_m=D*(m*pi/L)^2 + A*c^2/(m*pi/L)^2. First critical N=min over integer m>=1. For Delta above L*N/A, the stable first-mode branch has amplitude 2*sqrt(Delta/L-N/A)*L/(m*pi), reaction N; below critical the zero branch has reaction A*Delta/L. Benchmark chooses one of the symmetric postbuckling branches using a common sine perturbation at 1.2 times the reference critical shortening; subsequent steps use previous solution. This is a branch-selection verification, not spontaneous imperfection prediction or arc-length tracing through limit points.

## Provenance and reproduction

Original CPU replay and records recovered from previous turn; new independent eigenvector audit and targeted pytest rerun in this turn. Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, x86_64, FP64, one thread. Local reduced package contains the exact two existing Hermite functions, fingerprints matched original source: _hermite_1d length1011/FNV cef68a4a; hermite_cubic_1d length379/FNV4173ae83. All five new file Git blob hashes verified against executed files. Not a full checkout/CI. Original data not overwritten.

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_shallow_shell_postbuckling.py
python -m examples.adnum_c05
python -m examples.adnum_c05_memory
python -m examples.adnum_c05_modes
base64 -d docs/research/adnum_c05_cpu_summary.json.gz.b64 | gzip -d > c05_summary.json
```

Targeted pytest rerun 10/10 pass in 2.89s. Original evidence SHA256 66aff97996229d98cefa31ae01be2b343ab1ae3bccbccfc0f455b787d7bb33be; original memory SHA256 3410b9d14d827b4b5d6c11d39623e1c951f90b53a01fc3b5e7f07f06216e8b50. Decoded compact evidence SHA256 e9458fd54c605e3a4aa326efe4b7d16348b39aa63a94c12b48f99dfaf5d6183f. Full original histories and exact samples in CPU reproduction archive. New eigenmode audit SHA256 61b4eef72d03973d44ddc6088081b920d7c31583074e6e14b5c02640b6ea077d.

## Results

L=1,A=100,D=1/1200,c=0 or .1. 8/16/32 Hermite elements, all 18 critical eigenvalue evaluations pass 0.1% gate. Analytic continuous relative error:
|Elements|Flat|Curved|
|---:|---:|---:|
|8|3.27661e-5|2.86192e-4|
|16|2.06021e-6|1.84606e-5|
|32|1.2896e-7|1.1632e-6|

New actual eigenvector audit computes generalized eigenvectors, compares radial nodal samples to all resolvable sine modes. All six cases select the correct lowest mode (flat m=1; curved m=2), min absolute cosine 0.9999999999999999 and max relative eigen-residual 3.332e-11. At 32 elements curved first/second eigenvalues .058229044977881506/.08528071216254156. This audit explicitly distinguishes the measured mode from the reference label in the original benchmark.

126 timed Hessian calls (two curvatures x three sizes x three backends x seven repeats); max AD vs analytic relative difference 1.839e-16; FD 1.729e-9. 90 timed full eight-step paths all PASS, max nodal field relative error .000374454, normalized reaction error .000286192, force residual 8.669e-11. All 18 zero-displacement equilibrium negative controls rejected by tangent sign despite residual zero. Monotonic postbuckling branch only; no qualification of general three-dimensional buckling.

Curved full trajectory timing median ms (five repeats, includes reference checks):
|Elements|Analytic|FD|AD|
|---:|---:|---:|---:|
|8|5.341905|7.538333|41.148572|
|16|5.499114|6.778503|40.227776|
|32|6.739807|9.226693|45.170565|
AD/analytic at 32 =6.70x, no speed benefit. Both have 20 corrections at finest mesh. Compare same dense Hessian and algorithm, not scalar first gradient 3x rule. At 256 elements, separate process single-response RSS increments analytic/FD/AD 5.965/9.465/11.410 MiB, total peaks 270.555/274.313/334.160 MiB, output Hessian 2 MiB. One probe per configuration; not steady-state/full solve or exact allocator measurement.

## Limits

Full package CI, independent replay, actual general nonlinear shell buckling and limit-point continuation, nonaxisymmetric modes, Poisson effects, imperfection sensitivity, sparse/low-rank optimization and GPU/SDAA unverified. No engineering or publication qualification. Preserve original tolerances and solver defaults.
