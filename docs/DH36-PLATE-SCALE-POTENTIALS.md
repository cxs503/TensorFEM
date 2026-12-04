# Extending static moment redistribution across a locally loaded plate

Use a simply supported 20 mm DH36 plate with restrained corners, yield stress 374.2 MPa and uniform pressure on a central rectangular patch. Superpose strip, twisting and self-equilibrated Airy moment fields. Include the full plate half-span and the midpoint between the patch edge and the support among the potential widths along each axis in addition to 40%, 70% and 100% of the patch half-width. Full-width patches already have the plate-scale potential. The products of these widths allow moments to redistribute outside the loaded area.

Fit a directional moment bound then rescale against the spectral norm of every Bernstein control matrix. Check the assembled field independently with eigenvalues on partitioned Gauss nodes, four virtual-work integrals, the analytic uniformly loaded square and independent kinematic ridge bounds. Compare the best admissible lower bound with the existing upper bound using (upper − lower) / upper.

| Plate (m) | Patch (m) | Potentials | Previous lower (MPa) | Field (MPa) | Best lower (MPa) | Upper (MPa) | Remaining interval |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 × 1 | 0.5 × 0.5 | 25 | 1.538787 | 1.544270 | 1.544270 | 2.048945 | 24.631% |
| 2 × 1 | 2 × 1 | 9 | 0.523880 | 0.508877 | 0.523880 | 0.529146 | 0.995% |
| 1 × 1 | 1 × 1 | 9 | 0.898080 | 0.873057 | 0.898080 | 0.898080 | 0.000% |
| 2 × 1 | 1 × 0.25 | 25 | 1.670332 | 1.684239 | 1.684239 | 1.902763 | 11.485% |

[Previous patch-scale fields](DH36-STATIC-MOMENT-BASIS.md) · [Ridge-fitted kinematic references](DH36-RIDGE-FITTED-MESH.md) · [Field coefficients and verification residuals](assets/gap_pp3_von_karman/dh36-plate-scale-potentials.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-static-moment-basis.json --include-plate-scale --check-against docs/assets/gap_pp3_von_karman/dh36-plate-scale-potentials.json
```
