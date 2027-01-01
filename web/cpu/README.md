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

### plate.mjs • mitc4-winkler-cpu/1

`plate({n:12,E:1.4e9,h:.55,foundation:989*9.80665})` factors a free 24 × 48 m Mindlin plate (n × 2n uniform Q4, edge-tied shear) with a Winkler foundation in SI. Apply a normalized parabolic line traction at x=0 across ±4 m. Multiply `sample(x,y)` response by downward force in N to obtain w in m and extreme-fibre bending stresses in Pa. `compliance` is work-conjugate to this traction, not point deflection. Solve once per parameter set, then superpose for repeated load evaluations. Coordinates are local to the patch. Linear static small-deflection response, no cracks, water inertia or moving boundary in this kernel.

Run `node --test web/cpu/*.test.mjs` for force, both moments, symmetry, mesh and strip checks. Node 24.22.3, default material above, ν=0.3.

| n | compliance (m/N) | recovered max principal (Pa/N) | σxx at (4,0) (Pa/N) |
|---|---:|---:|---:|
|12|9.699522e-7|5.43721|2.11086|
|24|9.818739e-7|6.48387|2.26883|
|48|9.863384e-7|6.95804|2.32945|

The consistent support resultant differs from unity by <1e-8 and both first moments are below 1e-8 m. Refinement 24→48 changes compliance by 0.45% and recovered peak by 7.31% relative to n=24. Peak stress does not pass a 5% screen. Do not infer fracture accuracy or physical validation.

### girder.mjs · free-beam-cpu/1

Uniform free-free Euler–Bernoulli beam in an accelerating frame. Create with `girder({length:10,mass:10000,EI:1e7,dt:.001,n:12})`. Each step, accumulate `load(x,force,couple)` (m from the left end, N transverse, N m conjugate to positive slope), then call `advance()`. It returns applied resultants, strain plus kinetic energy (J) and maximum equilibrium residual (N, rotational equations scaled by element length). Read centre curvature in 1/m and alternating displacement/slope DOFs from `curvature` and `u`. The external rigid solver owns translation and rotation. Their exact consistent-mass projections are removed before the implicit Newmark average-acceleration solve. Rayleigh damping defaults to 3.5% at the first and third free bending frequencies. Linear small motion, uniform properties, no torsion, shear deformation or local plate stresses.

Run `node --test --test-isolation=none web/cpu/*.test.mjs`. Four girder checks include uniform inertial relief, opposite end moments, undamped energy after unloading and free vibration. Node 24.22.3, 0.1 ms time step, 10 m / 10,000 kg / EI=10⁷ N m², first frequency from one zero crossing. Continuum root cosh(β)cos(β)=1 gives 3.560819 Hz. Computed 3.564822 Hz (4 elements) and 3.560836 Hz (16 elements). The first pulse energy check initially included the half-step of external unloading work. The regression starts at the zero-load endpoint and retains 1e-8 relative tolerance. No ship-specific measurements.

### Free triangulated shell CPU v1

Use `shell({nodes,faces,dt,mass,E,nu,t,bending:1,damping:0})` from shell.mjs. Right-handed xyz in m, consistently wound triangular zero-based faces, positive step s, total lumped mass kg, Young modulus Pa, Poisson ratio, thickness m. The dimensionless bending multiplier applies only to edge rigidity. Damping is a mass coefficient in 1/s. Set nodal forces in load (xyz per node, N), call advance() once for each constant step. Loads clear automatically. Inspect u (m), v (m/s), vm (Pa, membrane von Mises per triangle), output energy terms (J), maximum edge moment per length (N) and maximum equilibrium residual (N).

The free linearized model combines constant strain plane stress triangles with changes of dihedral angle at interior edges. Its edge energy is D L θ²/(2 d) for edge length L and mean adjacent triangle height d. Six rigid modes are projected out in the mass inner product. A band Cholesky factorization is reused by dissipative backward Euler. Order nodes spatially. This strip bending approximation is mesh dependent, without a general twisting patch guarantee. No transverse shear, local yield or large rotation of the elastic deformation. Membrane von Mises excludes bending stress. Structures and application loads require independent validation.

Run `node --test --test-isolation=none web/cpu/*.test.mjs`. Node 24.22.3 passed 13 checks, including axial/shear patch, free acceleration on a fold, energy and transient balance. On a 1 m square bent with curvature 0.01/m, E=200 GPa, ν=0.25 and t=10 mm, 8/16/32 strips reproduce 0.875/0.9375/0.96875 of the analytical energy. The missing half strips at two free ends explain that specific first-order error.

### Contact coupling in tri-shell-cpu/2

Set the noncontact nodal load in N and call begin(). Each port(H) is valid until finish(). A sparse H lists [DOF, coefficient] pairs. Its adjoint both samples normal velocity in m/s and distributes work-conjugate impulses in N s. For elastic effective matrix A and rigid-mode force projection P, the response to one impulse is A⁻¹ P H. The port exposes its scalar effective inverse mass, speed() and apply(signedImpulse). The trial velocity is shared across all contacts, retaining the off-diagonal response. finish() commits once, with backward Euler work, mass damping, numerical dissipation and signed energy defect balance in J. The ordinary advance() interface remains available. Only the shell energy budget is assessed here.

patch(nodes,weights,point,direction) accepts nonnegative tributary weights on at least three non-collinear vertices. It corrects the eccentricity of the applied force with a couple distributed by the weighted patch inertia. This minimizes the sum of squared force corrections divided by the weights. Use the returned H with port(). This operator preserves resultants and rigid virtual work. It cannot establish the physically correct footprint or a converged stress at a point load.

Run node --test --test-isolation=none web/cpu/*.test.mjs. Node 24.22.3 passed 15 tests, including a 50-step comparison to direct nodal loading (velocity within 1e-12 m/s), reciprocal cross-port response, energy balance within 1e-11 J for that fixture and an eccentric load with rigid virtual work error below 1e-12. No full system or vessel qualification is inferred.

### Triangular shell v3 — optional centroidal lines

Call `shell({...options,members:[{ids:[0,2,4],axis:[0,0,1],A:.002,rho:7850,I1:2e-5,I2:1e-6,c1:.15,c2:.03}]})`. SI throughout. Use ordered collinear node indices per run, no overlapping segments. The projection of axis normal to the line defines deflection direction 1. Direction 2 is tangent cross direction 1. I1 and I2 are second moments for deflection in those directions and c1, c2 bound the distances from the centroid. Lines share the shell E, damping, and translations. Each segment contributes EA L ε²/2 and half its mass to each end. The specified total mass includes all lines. The residual mass is area lumped. For each interior node, take the projected difference of segment slopes divided by mean segment length h. Add EI h κ²/2 per axis before factorization and include it in the energy balance. Free terminal half cells supply no curvature energy. Two-node runs are axial only. Break runs at corners. This small-strain approximation omits torsion, offsets, connection rigidity, shear deformation, rotary inertia, yield and buckling.

`segments` index the signed tensile normalForce (N) and memberStress (Pa, upper bound |N|/A + E Σ cᵢ |κᵢ| maximized over adjacent joints). `jointNodes` index moment1 and moment2 (signed EIκ in N m). Both orders follow supplied runs. The step returns memberEnergy (J) and memberPeak (Pa). Shell membrane vm remains separate. `inspect` restores live state after evaluating the test field.

Reproduce from this repository root with Node v24.22.3

```sh
node --test --test-isolation=none web/cpu/*.test.mjs
git show 0e10197:web/cpu/shell.mjs > /tmp/old-shell.mjs
node web/cpu/shell-bench.mjs /tmp/old-shell.mjs
```

19 tests passed. The unequal-grid quadratic strip recovers the curvature and 0.75, 0.875, 0.9375, 0.96875 of the continuous energy for 4, 8, 16, 32 segments (missing end half cells). Port impulse and energy checks use 1e-6 N residual and 1e-10 J balance thresholds. On a shared Xeon Platinum 8573C, 250 steps of the unreinforced 900-DOF cylinder with one port took 291.64 ms vs 388.88 ms on v2 (median of five alternating blocks after two warm-ups, assembly excluded). Displacement, velocity and membrane stress arrays compared exactly after every block. These are numerical checks and a kernel timing only. Physical validation requires independent section and loading data.

### Triangular shell v4 — optional batched back substitution

The synchronous begin / port / finish workflow remains available. In a
partitioned application, prepare one copy of the immutable band factors per
shell and associate the copy with a trusted worker for that shell only.

```js
const factor = model.factorCopy()
model.begin(true)
const port = model.port(H)
const ready = model.resolveBatch(data => solveShellBatch(factor, data))
// Assemble independent rows here. In production the executor can send
// the Float64Array to another thread and return a promise.
await ready
port.apply(impulse)
const result = model.finish()
```

solveShellBatch(factor, data) from shell.mjs solves in place, one contiguous
column per RHS (trial velocity, then projected port loads in insertion order).
The executor may transfer the data buffer. Use the matching factor copy,
including timestep, mass, mesh and stiffness, for every batch. Never mix
copies between models. A failed promise or malformed result leaves the batch
open for retry. No contact iteration can use an unresolved response. Neither
the step size nor force sampling changes. The application owns scheduling,
transport, timeouts and fallback. No thread is created by TensorFEM.

Node 24.22.3, run `node --test --test-isolation=none web/cpu/*.test.mjs`.
21 tests passed, including exact serial equality over 64 steps with zero
to three coupled ports and explicit failures for invalid responses and
reentry. `node web/cpu/shell-bench.mjs /tmp/v3.mjs` with v3 from
26716bd82a18ed3fb7dbd07d406333e56066f6bf compared all cylinder states
exactly. Median 250-step times were 491.86 ms and 491.17 ms on a shared
Xeon Platinum 8573C. This checks the synchronous path only. No parallel
speedup or physical validation is inferred from this test.

### Transient MITC4 patches • mitc4-winkler-cpu/2

```js
import {plate} from './plate.mjs';
const model=plate({n:12,E:1.4e9,h:.55,foundation:989*9.80665});
const transient=model.dynamic({density:906,dt:.0025,alpha:5});
const p=transient.patch();
for(let i=0;i<40;i++)p.advance(1e5);
console.log(p.w,p.peak,p.kinetic+p.strain,p.sample(4,0));
```

SI. The static API is unchanged. Each patch owns the complete nodal
motion history and shares a band factor and a unit impulse response.
Backward Euler uses the tributary lumped masses ρhA and rotary inertias
ρh³A/12 per slope, with C = αM (α in 1/s). The effective matrix is
(1+αΔt)M + Δt²K. For implicit contact replace advance(force_N) by a
pair of calls. predict() returns the unloaded next edge speed. Add
transient.effective times the trial downward impulse in N·s for the
contact iteration. Call finish(acceptedImpulse) exactly once afterwards.
w and speed are pressure-weighted edge motion, mean is area-mean deflection.
sample includes local speed. Work and mass damping dissipation are
cumulative J. Their difference also includes time discretization losses
in addition to the current kinetic and strain energy.

Run `node --test --test-isolation=none web/cpu/*.test.mjs` from the root.
Node 24.22.3 passed 24 tests. The uniform mode satisfies integrated force
balance to 1e-4 N and approaches its analytical response at first order.
Tests also cover free decay, work inequality, an independent stiffness
quadratic form, shared-factor isolation, and recovery of the static limit.
For the 100 kN step above, at 0.1 s the edge motion at n=6,12,24 was
25.724, 31.001, 32.486 mm. Peak stresses were 0.233, 0.412, 0.519 MPa.
Halving dt twice at n=12 gave 31.052 and 31.084 mm. The peak stress
is mesh sensitive. Independent linear patches have fixed local frames,
no crack boundaries, fluid added mass or cross-patch inertia. Damping
is an input assumption. These checks do not validate fracture physics.

### Cracked transverse plate · cracked-sheet-cpu/1

`sheet.mjs` exports sheet({nodes,faces,links,E,h,density,water,dt,nu,alpha,ligaments,incremental}).
SI. A node has x, y, tributary area and optional fixed flag. Faces and
links are triples and pairs of zero-based indices. Each triangle needs
all three links. Provide one damage entry per link, initially zero.
Each active node carries one downward displacement and its velocity
with mass ρhA. The reference mesh is fixed. A free bending edge uses the
same discrete Kirchhoff energy as shell.mjs, D L Δθ²/(2d), where D is
Eh³/(12(1−ν²)), L is the common edge length, d is half the sum of the
triangle altitudes, and Δθ is the signed normal derivative jump of the
piecewise affine displacement. Free boundaries have no exterior hinge.
Fixed nodes constrain displacement only.

```js
import {sheet} from './sheet.mjs';
const m=sheet({nodes:[[0,0],[1,0],[0,1],[1,1]].map(([x,y])=>({x,y,area:.25})),
  links:[[0,1],[0,2],[1,2],[1,3],[2,3]],faces:[[0,1,2],[1,2,3]],
  E:1.4e9,h:.55,density:906,water:989,dt:.0025,alpha:5});
const damage=new Float64Array(5);
m.begin(damage);
m.port(0).apply(25);
m.finish();
damage[2]=1;
m.begin(damage);
m.finish();
console.log(m.stats,m.release([0,1,2,3]));
```

Each hinge stiffness scales with one minus the greatest damage on the
five links of its two triangles. A severed triangle removes every hinge
that used it. At fixed w, lost elastic energy is recorded once as modeled
fracture work. This is a stencil deletion law, with mesh-dependent
dissipation. If positive transverse ligament stiffnesses (N/m) are
provided, a live link losing its last bending stencil receives a spring
with zero initial slip at that step. It then carries signed transverse
force. stress gives undamaged fibre stress in Pa per hinge link and
shear gives undamaged transverse force on the first endpoint in upward N.
Unbraced mechanisms can remain if ligaments are omitted.

Call begin(damage), use port(i,c) for work-conjugate scalar channels
with signed coefficient c, then finish(). Trial speed is c times velocity.
apply(J) adds c J N·s to node i and updates all ports in the same step.
Invalid, fixed and retired ports are rejected. release(indices) accepts
a union of disconnected live components after finish. The caller must
transfer outgoing kinetic, buoyancy potential and surviving elastic
modes into the receiving model. Retired w and v retain their last values
for inspection. Mutating these arrays externally invalidates the initial
zero-state energy contract.

The hydrostatic potential at a node is k y (w−y/2), with k=ρwater g A
and y equal to w clipped to [−draft,h−draft]. Each step uses force
−k(y₀+Δw). Backward Euler dissipation is assembled independently from
half the squared mass norm of Δv, half the elastic norm of Δw, and
k(y₀+Δw)Δw−ΔUhydro. Physical damping work is α Δt v₁ᵀ M v₁. Compare
these and the cumulative contact work with stored energy, released
energy and fracture work using stats.residual_J. Independent Cholesky
rows preceding the first changed index are reused in descending x order.
Set incremental=false to reassemble and refactor the full band.

Run `node --test --test-isolation=none web/cpu/*.test.mjs`. Node 24.22.3
passed 31 tests. On a square cylindrical bending patch the discrete
energy error is 1/n for n=2,4,8. Other checks include an analytical
two-port inverse, rigid tilt, damage, loss of cross-crack influence,
hydrostatic clipping, release and exact full versus partial refactor
agreement on 50 sequential updates. Small slope transverse model only.
No rotational inertia, membrane stiffening, crack tip enrichment, water
added mass or experimental qualification of damage and shear parameters.

## Cracked sheet CPU v2

`m.cutEnergy(linkId, alreadyCut)` evaluates the positive loss of stored
energy in joules at the present displacement. Supply a predicate over link
IDs accepted earlier in this sweep. A shared stencil contributes at most
once. A surviving slip spring contributes only to its own cut. This is a
fixed-configuration discrete energy difference, without a crack-tip
continuum solution or displacement re-equilibration.

Use `m.begin(damage, external, returns)` to add nodal loads (N, down
positive, including pressure) and an optional ordered list of
`{id,fraction}` for newly severed, previously intact links. Omit the
last two arguments for v1 behavior. Fractions in [0,1] return a portion
of the allocated strain loss to transverse kinetic energy before the
implicit step. Submit all simultaneous cuts in their allocation order,
including zero-fraction cuts that share stencils with later ones.
For an element gradient g and velocity v, the impulse J solves
J gᵀv + J² gᵀM⁻¹g/2 = fraction times released energy.
Choose the smaller absolute root and, for zero projection, unload strain.
Free hinge gradients annihilate affine motions. Fixed nodes receive
constraint reactions. A two-point vertical spring preserves the net
vertical momentum only. This is a numerical energy-return hypothesis.
No calibration of the mode partition or crack-wave spectrum is implied.

stats.fracture_J is the gross stiffness loss. Subtract stats.returned_J
for the net sink. Input work includes distributed forces. The optional
profile solve skips exact leading zeros. Use skyline=false with
incremental=false for a full band reference. For large elastic terms
(dt² times any single modal diagonal above 64 nodal masses) finish()
performs one iterative refinement using the element force residual.

Run `node --test --test-isolation=none web/cpu/*.test.mjs` on Node 24.22.3.
35 tests passed. The 10 by 10 stress test with 50 changing cuts exceeded
the original 1e-6 J gate before refinement (final residual −7.63e-6 J).
The final residual after refinement was −2.64e-10 J. The profile and
full-band solutions agree exactly on displacements and velocities.
The square test independently measures impulse work, net momentum and
first moments at recovery fractions 0, 0.4 and 1.
