# TensorFEM floating strip CPU v1

Run `node web/cpu/beam.test.mjs` with Node. No runtime dependency in the browser.

```js
import {floatingStrip} from './web/cpu/beam.mjs';
const r=floatingStrip({length:18,widths:Array(16).fill(8),E:1.4e9,h:.6});
console.log(r.compliance,r.flexure,r.stress,r.station,r.support);
```

Free Euler–Bernoulli strip on a bilateral Winkler bed. SI, downward 1 N
at x=0, constant thickness h, one width per equal-length element. Foundation
modulus is weight density (N/m³), default 989 × 9.80665. Hermite consistent
foundation and bending matrices correspond to src/tensorfem/beam_foundation.py.
The banded solve eliminates clamped bending variables before recovering two
rigid modes from a 2×2 Schur complement. Output u alternates deflection and
slope. Multiply by the applied load in newtons. Compliance is total tip m/N,
flexure removes the rigid equilibrium contribution, stress is the largest
absolute surface stress per newton across element ends, station its x in m,
and support the integrated vertical reaction in N.

The tests check the force and moment balance, rigid compliance 4/(k b L),
16 vs 64 element compliance, width variation, invalid inputs and a short stiff
fragment. TensorShip compares the full displacement vector against independent
PyTorch assembly. This is a small-deformation static 1D response. Transverse
plate stresses, tensile release, dynamics and crack evolution need other models.
