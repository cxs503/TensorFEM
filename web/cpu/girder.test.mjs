import test from 'node:test';
import assert from 'node:assert/strict';
import {girder} from './girder.mjs';
const base={length:10,mass:10000,EI:1e7,dt:.001,n:12};
test('rigid acceleration projection, validation and force ledger',()=>{
  const b=girder(base);
  for(let i=0;i<base.n;i++)for(const t of [-1,1])b.load((i+.5+t/Math.sqrt(12))*b.h,50);
  const r=b.advance();
  assert.equal(r.force,1200);assert.ok(Math.abs(r.moment)<1e-9&&r.energy<1e-18);
  assert.throws(()=>b.load(-1,0));assert.throws(()=>girder({...base,EI:0}));
});
test('self-equilibrated end couples recover constant curvature',()=>{
  const b=girder({...base,damping:.2});
  let r;
  for(let j=0;j<3000;j++){b.load(0,0,-5000);b.load(10,0,5000);r=b.advance();}
  assert.ok(b.curvature.every(k=>Math.abs(k/.0005-1)<1e-4));
  assert.ok(r.residual<1e-5);
});
test('undamped free vibration conserves energy after a point pulse',()=>{
  const b=girder({...base,damping:0});
  b.load(4.6,1e5,1e4);
  b.advance(); // pulse peak. The unloaded endpoint still receives half a trapezoid.
  const E=b.advance().energy;assert.ok(E>0);
  for(let i=0;i<600;i++)assert.ok(Math.abs(b.advance().energy/E-1)<1e-8);
});
test('free-free first frequency converges to analytical root',()=>{
  const exact=4.730040745**2*Math.sqrt(base.EI/(base.mass*base.length**3))/(2*Math.PI);
  // Orthogonality to rigid motion permits the exact first mode as initial shape.
  function solve(n,dt){
    const b=girder({...base,n,dt,damping:0}),p=4.730040745;
    const d=(Math.cosh(p)-Math.cos(p))/(Math.sinh(p)-Math.sin(p));
    for(let j=0;j<=n;j++){
      const x=j*p/n;
      b.v[2*j]=Math.cosh(x)+Math.cos(x)-d*(Math.sinh(x)+Math.sin(x));
      b.v[2*j+1]=(Math.sinh(x)-Math.sin(x)-d*(Math.cosh(x)+Math.cos(x)))*p/base.length;
    }
    let prev=0;
    for(let i=0;i<1/dt;i++){
      b.advance();
      if(prev<0&&b.u[0]>=0)return 1/((i-prev/(b.u[0]-prev))*dt);
      prev=b.u[0];
    }
    throw Error('missing crossing');
  }
  const coarse=solve(4,.0001),fine=solve(16,.0001);
  console.log({exact,coarse,fine});
  assert.ok(Math.abs(fine/exact-1)<1e-4&&Math.abs(fine-exact)<Math.abs(coarse-exact));
});
