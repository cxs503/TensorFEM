# Residual normalization near the end of DH36 unloading

On the same [three grids and two pressure ladders](DH36-3MPA-THREE-GRIDS.md), evaluate the norm that sets the Newton stopping threshold. For pressure p the solver accepts a step when its free residual norm is at most 1e-8 times max(1, ||p f||), where f is the free nodal load at unit pressure. The applied load in this case has only vertical force components. The 1 N normalization crossover is a property of the mesh and the patch.

For a mesh-aligned rectangular patch of m by n elements, each axis has weights (1/2, 1, ..., 1, 1/2). The product weights sum to the patch area after multiplication by dx dy. Their Euclidean norm is dx dy sqrt((m−1/2)(n−1/2)). Compare this expression to the assembled free-load vector and independently check that the total vertical load for a unit pressure equals 0.25 N.

| Mesh | Pressure giving unit load norm (Pa) | Last accepted pressure (Pa), coarse / fine | Residual threshold there, coarse / fine |
|---|---:|---:|---:|
| 24 × 12 | 26.1818 | 0 / 0 | 1e-8 / 1e-8 |
| 32 × 16 | 34.1333 | 0 / 0 | 1e-8 / 1e-8 |
| 48 × 24 | 50.0870 | 82.0756 / 80.3471 | 1.63866e-8 / 1.60415e-8 |

Both fine-mesh paths stop above the crossover. The accepted endpoint pressures alone do not reveal the residual reached by rejected Newton iterates. Recovering the committed state and measuring those iterates separately is needed to diagnose the zero-load failure.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_patch_unload_force_scale.py "$d" --check-against "$d/dh36-unload-force-scale.json"
```

[Assembled norms, analytic reference and six endpoint thresholds](assets/gap_pp3_von_karman/dh36-unload-force-scale.json)
