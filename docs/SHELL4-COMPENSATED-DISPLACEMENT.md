# Retaining small Shell4 Newton displacement increments

A unit square, thickness 0.1 m, E=200000 Pa and ν=0.3 has a single free transverse nodal displacement. Zero rotations and the centre-point Q4 shear rule give stiffness ½ κGt, because the two shape-function derivatives at the centre have magnitude ½. Apply a transverse force equal to this stiffness times the target deflection. Superpose a uniform normal translation of 0, +2³⁰ or −2³⁰ m as a floating-point stress test. Check positive and negative increments with the dense and sparse tangent solvers.

Supply a zero tensor as `displacement_correction` on the first increment. During iteration the solver retains the roundoff in each nodal update and combines the low parts after differencing translations within the element. Pass both returned displacement tensors to assembly or to the next increment. The patch-pressure driver supports `--compensated-zero-load` for the final zero-pressure solve. Existing convergence tolerances apply.

All 12 reference increments were recovered in two Newton iterations; reassembling the displacement pair gave a free-force residual of at most 4.24e-22 N. With a +2³⁰ m translation the 2⁻³⁰ m increment is below one floating-point spacing. Reassembling its rounded displacement alone leaves −2.98500825e−6 N in the free internal-minus-external force. The case verifies numerical representation with an analytic force. Full plate unloading needs separate load-path, mesh and material checks.

[Raw measurements](assets/gap_pp3_von_karman/compensated-shell-increment.json) · [DH36 unloading residual scale](DH36-UNLOAD-FORCE-SCALE.md)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_shell4_compensated_increment.py --check-against docs/assets/gap_pp3_von_karman/compensated-shell-increment.json
python -m pytest -q tests/test_layered_shell4_plasticity.py -k sub_ulp
```
