"""Split the certified field's hinge gap into principal moment capacity and direction."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.verify_dh36_hinge_work_gap import measure


def verify(directory):
    baseline = json.loads((directory/"dh36-hinge-work-gap.json").read_bytes())
    capacity = measure(directory, 64, "capacity")
    direction = measure(directory, 64, "direction")
    check = measure(directory, 32, "direction")
    output = []
    for old, cap, axis, independent_order in zip(baseline, capacity, direction, check, strict=True):
        if any((r["plate_m"], r["patch_m"]) != (old["plate_m"], old["patch_m"])
               for r in (cap, axis, independent_order)):
            raise ValueError("inconsistent archived plate or load")
        regions = {}
        for key, total in old["work_gap_components"].items():
            a = cap["work_gap_components"][key]
            b = axis["work_gap_components"][key]
            np.testing.assert_allclose(a+b, total, rtol=1e-12, atol=1e-7)
            check_error = abs(b-independent_order["work_gap_components"][key])
            if check_error > .01:
                raise ArithmeticError("quadrature orders differ by more than 0.01 Pa")
            regions[key.removesuffix("_Pa")] = dict(capacity_Pa=a, direction_Pa=b,
                                                     total_Pa=total, order_difference_Pa=check_error)
        output.append(dict(plate_m=old["plate_m"], patch_m=old["patch_m"], regions=regions,
                           field_lower_Pa=old["lower_field_Pa"], upper_Pa=old["upper_Pa"]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2, allow_nan=False))
