"""Check the actual swapped-layer observables against the reflected beam reference."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
refs = {row['nx']: row for row in json.loads((root/'unequal.json').read_text()) if row['m']==2}
swaps = json.loads((root/'layer-swap.json').read_text())
assert sorted(r['nx'] for r in swaps)==sorted(refs)==[12,24,48]
result = []
for row in swaps:
    previous = refs[row['nx']]
    assert previous['measured']==row['original']
    tip, upper, lower = previous['reference']
    recovered_tip, recovered_upper, recovered_lower = row['mirrored_back']
    expected = [-tip, lower, upper]
    actual = [-recovered_tip, recovered_lower, recovered_upper]
    errors = [abs(v/ref-1) for v,ref in zip(actual,expected,strict=True)]
    result.append(dict(nx=row['nx'],expected=expected,actual=actual,relative_errors=errors,
                       physical_pass=max(errors)<=0.02,symmetry_pass=max(row['errors'])<=1e-7))
print(json.dumps(result,indent=2,allow_nan=False))
assert all(r['physical_pass'] and r['symmetry_pass'] for r in result)
