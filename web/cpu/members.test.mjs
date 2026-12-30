import test from 'node:test';
import assert from 'node:assert/strict';
import {shell} from './shell.mjs';

const E=210e9,section={axis:[0,0,1],A:.002,rho:7850,I1:2e-5,I2:1e-6,c1:.15,c2:.03};
function strip(xs,change={}){
  const nodes=xs.flatMap(x=>[[x,0,0],[x,1,0]]),faces=[];
  for(let i=2;i<nodes.length;i+=2)faces.push([i-2,i,i-1],[i-1,i,i+1]);
  return shell({nodes,faces,E,t:.008,mass:800,dt:.001,
    members:[{...section,ids:xs.map((_,i)=>2*i),...change}]});
}
function near(x,y,tol=1e-10){assert.ok(Math.abs(x-y)<=tol*Math.max(1,Math.abs(y)),[x,y].join(' vs '));}

test('line mass, rigid motion and axial patch on unequal spans',()=>{
  const q=strip([0,.24,.5,1]),e=2e-4;
  near(q.memberMass,15.7);
  near(q.M.reduce((a,b)=>a+b)/3,800);
  const r=q.nodes.flatMap(([x,y,z])=>[2+y-z,3+z-x,4+x-y]);
  near(q.inspect(r).memberEnergy,0);
  const a=q.inspect(q.nodes.flatMap(([x])=>[e*x,0,0]));
  near(a.memberEnergy,.5*E*section.A*e*e);
  near(a.memberPeak,E*e);
  q.load.set(r.map((v,i)=>v*q.M[i]));
  assert.ok(q.advance().maxU<1e-16);
});
test('unequal span curvature in both planes and end-cell convergence',()=>{
  const a=.002,b=-.001;
  for(const n of [4,8,16,32]){
    const q=strip(Array.from({length:n+1},(_,i)=>(i/n)**2));
    const r=q.inspect(q.nodes.flatMap(([x])=>[0,b*x*x/2,a*x*x/2]));
    near(r.memberPeak,E*(section.c1*a-section.c2*b));
    near(r.memberEnergy/(.5*E*(section.I1*a*a+section.I2*b*b)),1-1/n);
  }
});
test('coupled port equilibrium, signed forces, moments and total energy',()=>{
  const q=strip([0,.25,.5,.75,1]);
  let old=Infinity;
  for(let i=0;i<80;i++){
    q.begin();
    if(!i)q.port([[12,1],[14,1]]).apply(1);
    const s=q.finish(),energy=s.memberEnergy+s.membrane+s.flexural+s.kinetic;
    assert.ok(energy<=old+1e-12&&s.memberEnergy>0&&s.residual<1e-6);
    near(s.balance,0);
    near(q.normalForce[0],E*section.A*(q.u[6]-q.u[0])/.25);
    near(q.moment1[0],E*section.I1*(q.u[2]-2*q.u[8]+q.u[14])/.25**2);
    near(s.memberPeak,Math.max(...q.memberStress));
    old=energy;
  }
});
test('reject bent, repeated, overweight or invalid sections',()=>{
  for(const m of [{ids:[0,2,5]},{ids:[0,0]},{ids:[0,2,0]},{axis:[1,0,0]},{A:3},{c1:0},{I2:NaN}])
    assert.throws(()=>strip([0,.25,.5,.75,1],m),RangeError);
});
