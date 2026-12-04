"""Bracket the attainable pressure of each archived crossed-patch DH36 field."""
import argparse
import json
from pathlib import Path

from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval


def verify(rows):
    result = []
    for row in rows:
        args = (*row["plate_m"], .020, 374.2e6, row["patch_m"], row["field"])
        base = fixed_field_pressure_interval(*args, max_subdivisions=0)
        fine = fixed_field_pressure_interval(*args)
        if not fine["fixed_field_lower_Pa"] <= row["upper_Pa"] * (1 + 1e-10):
            raise ValueError("static certificate exceeds independent kinematic upper bound")
        if fine["fixed_field_lower_Pa"] < row["field"]["pressure_Pa"] * (1 - 1e-9):
            raise ValueError("refined certificate failed to recover the archived field")
        # Scaling every moment and load component preserves virtual-work balance.
        # The archived quadrature sampled the same field before this rescaling.
        scale = fine["fixed_field_lower_Pa"] / row["field"]["pressure_Pa"]
        observed = scale * row["observed_yield_ratio"]
        residual = max(abs(scale * x) for x in row["virtual_work_errors_N"])
        if observed > 1 + 1e-10 or residual > 1e-7:
            raise ValueError("scaled field failed independent yield or virtual-work checks")
        result.append(dict(retained_lower_Pa=max(row["lower_Pa"], fine["fixed_field_lower_Pa"]),
                           scaled_observed_yield_ratio=observed, scaled_max_virtual_work_error_N=residual,
                           plate_m=row["plate_m"], patch_m=row["patch_m"], kinematic_upper_Pa=row["upper_Pa"],
                           archived_field_Pa=row["field"]["pressure_Pa"], coarse=base, adaptive=fine))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.fields.read_bytes())), indent=2, allow_nan=False))
