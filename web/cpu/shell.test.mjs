import test from 'node:test';
import assert from 'node:assert/strict';
import {shell} from './shell.mjs';
const make=(cfg={})=>shell({nodes:[[0,0,0],[1,0,0],[0,1,0],[1,1,0]],faces:[[0,1,2],[2,1,3]],
  E:200e9,nu:.25,t:.01,mass:50,dt:.001,...cfg});
test('affine membrane and shear patches reproduce plane stress',()=>{
  const q=make(),a=1e-4;
  for(const [u,target] of [[q.nodes.flatMap(([x,y])=>[x*a,-y*a*.25,0]),200e9*a],
    [q.nodes.flatMap(([x,y])=>[y*a,0,0]),Math.sqrt(3)*80e9*a]])
    assert.ok(Math.abs(q.inspect(u).peak/target-1)<1e-12);
});
test('folded rigid modes, free acceleration and invalid faces',()=>{
  const q=make({nodes:[[0,0,0],[1,0,0],[0,1,0],[1,1,.7]]});
  const r=q.nodes.flatMap(([x,y,z])=>[2+y-z,3+z-x,4+x-y]);
  const s=q.inspect(r);
  assert.ok(s.flexural+s.membrane<1e-16);
  q.load.set(r.map((x,i)=>x*q.M[i]));
  assert.ok(q.advance().maxU<1e-16);
  assert.throws(()=>make({faces:[[0,1,2],[1,2,3]]}));
});
test('cylindrical bending energy converges to strip reference',()=>{
  function ratio(n){
    const nodes=[],faces=[],k=.01;
    for(let i=0;i<=n;i++){
      nodes.push([i/n,0,0],[i/n,1,0]);
      if(i){const j=2*i;faces.push([j-2,j,j-1],[j-1,j,j+1]);}
    }
    const q=make({nodes,faces}),a=q.inspect(nodes.flatMap(([x])=>[0,0,.5*k*x*x]));
    return a.flexural/(.5*k*k*200e9*.01**3/(12*(1-.25**2)));
  }
  const ratios=[8,16,32].map(ratio);console.log({ratios});
  ratios.forEach((x,i)=>assert.ok(Math.abs(x-(1-1/(8*2**i)))<1e-9));
});
test('transient equilibrium, nonnegative energy and passive decay',()=>{
  const q=make();q.load[2]=10;
  let previous=Infinity;
  for(let i=0;i<60;i++){
    const s=q.advance(),e=s.flexural+s.membrane+s.kinetic;
    assert.ok(e>0&&e<=previous+1e-12&&s.residual<1e-8);
    previous=e;
  }
});
