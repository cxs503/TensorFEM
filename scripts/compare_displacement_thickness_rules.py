"""Compare independent pressure/deflection paths under three shell thickness rules."""
import argparse
import json
from pathlib import Path

from verify_displacement_section_hardening import compare_controls

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    data = {scheme: [compare_controls(1e9, refine, scheme) for refine in (False, True)]
            for scheme in ('corrected_midpoint', 'midpoint', 'gauss')}
    if args.check_against and data != json.loads(args.check_against.read_bytes()):
        raise ValueError('pressure/deflection comparison differs from archived single-thread run')
    print(json.dumps(data, indent=2, allow_nan=False))
