# DH36 plate at 3 MPa: a converged ramp with an incomplete unload

Use the restrained 2 × 1 × 0.020 m plate, central 0.5 × 0.5 m pressure patch, −20 °C DH36 material, 1 GPa hardening and nine layers with two Gauss points per layer. On the 24 × 12 mesh extend the original loading history from 1.923788169 MPa through 2.25, 2.50, 2.75 and 3.00 MPa. Aim for zero pressure in three unloading targets with automatic step bisection.

All twelve previously archived loading points reproduced. The first-yield pressure was 859073.527 Pa; the independent same-mesh elastic surface-stress root is 859073.059 Pa (difference +0.467 Pa). The plate reached the prescribed 3 MPa at a centre deflection of 27.22208 mm. This establishes the reached load, while the limit-load result remains unresolved.

| Unloading measurement | Observed value |
|---|---:|
| Completed prescribed pressure targets | 2 of 3 |
| Accepted unloading points including subdivisions | 21 |
| Last equilibrated pressure | 32.42493 Pa |
| Deflection under that remaining pressure | 9.88163 mm |
| Permanent deflection at zero pressure | Withheld |

The raw historical record retains its original candidate displacement and invalidity flag. The matrix summary now presents a null permanent-set value for an incomplete unload, including when rebuilding the summary from previously written records. The curve remains available for investigating the Newton residual at small external pressure.

```bash
git checkout dbd78c2bafc1288177397d0c0dfff3c77d41ad63
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/check_patch_plate_unload_endpoint.py "$d/plate-3mpa-24x12-coarse.json" "$d/unload-24x12-3.json" "$d/elastic_surface_yield.json" --mesh 24x12 --check-against "$d/plate-3mpa-24x12-coarse-endpoint.json"
python scripts/gap_pp3_3grid_study.py --grids 24x12 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/plate-24x12-3mpa.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-24x12-3mpa.json "$d/unload-24x12-3.json" "$d/elastic_surface_yield.json" --mesh 24x12 --check-against "$d/plate-3mpa-24x12-coarse-endpoint.json"
```

[Original load and unload trajectory](assets/gap_pp3_von_karman/plate-3mpa-24x12-coarse.json) · [Endpoint audit](assets/gap_pp3_von_karman/plate-3mpa-24x12-coarse-endpoint.json) · [Independent first-yield calculation](assets/gap_pp3_von_karman/elastic_surface_yield.json)

[Zero-pressure follow-up with relative shear strain](DH36-3MPA-ZERO-EQUILIBRIUM.md)
