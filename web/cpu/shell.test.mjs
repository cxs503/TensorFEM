import test from 'node:test';
import assert from 'node:assert/strict';
import {shell,solveShellBatch} from './shell.mjs';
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

test('interacting condensed ports equal independent nodal solve and expire after step',()=>{
  const a=make(),b=make(),H=[[2,.3],[5,.7]],G=[[11,1]];
  for(let i=0;i<50;i++){
    const f=5*Math.sin(i);
    a.load[8]=b.load[8]=f;
    a.begin();
    const h=a.port(H),g=a.port(G);
    const before=h.speed(),other=g.speed();
    h.apply(.003);g.apply(-.002);h.apply(.001);
    const speed=h.speed(),cross=(g.speed()-other+.002*g.effective)/.004;
    assert.ok(Math.abs(speed-(before+.004*h.effective-.002*cross))<1e-13);
    const stats=a.finish();
    for(const [j,k] of H)b.load[j]+=4*k;
    b.load[11]-=2;b.advance();
    assert.ok(a.v.every((x,k)=>Math.abs(x-b.v[k])<1e-12));
    assert.ok(Math.abs(stats.balance)<1e-11&&stats.loss>=0);
    assert.throws(()=>h.apply(1),/expired/);assert.throws(()=>a.finish());
  }
});

import {patch} from './shell.mjs';
test('eccentric footprint retains force, moment and rigid virtual work',()=>{
  const nodes=[[0,0,0],[2,0,1],[0,2,0],[2,2,.2]],p=[.3,1.4,2],n=[.6,0,-.8];
  const h=patch(nodes,[[0,1],[1,.4],[2,.2],[3,.2],[2,.2]],p,n);
  const f=[0,0,0],spin=([x,y,z])=>[y-2*z,3*z-x,2*x-3*y];
  let work=0;
  for(const [j,a] of h){f[j%3]+=a;work+=a*spin(nodes[Math.floor(j/3)])[j%3];}
  assert.ok(f.every((a,i)=>Math.abs(a-n[i])<1e-12));
  assert.ok(Math.abs(work-spin(p).reduce((s,v,k)=>s+v*n[k],0))<1e-12);
  assert.throws(()=>patch(nodes,[[0,1],[1,1]],p,n),/collinear/);
});

test('deferred factor application matches every serial contact and shell state exactly',async()=>{
  const a=make(),b=make(),factor=b.factorCopy();
  for(let i=0;i<64;i++){
    a.load[7]=b.load[7]=Math.sin(i*.1);
    a.begin();b.begin(true);
    const A=[],B=[];
    for(const H of [[[2,.3],[5,.7]],[[11,1]],[[2,-1],[7,.4]]].slice(0,i%4)){
      A.push(a.port(H));B.push(b.port(H));
    }
    await b.resolveBatch(data=>solveShellBatch(factor,data));
    for(let j=0;j<A.length;j++){
      assert.equal(A[j].effective,B[j].effective);
      assert.equal(A[j].speed(),B[j].speed());
      A[j].apply(.002);B[j].apply(.002);
    }
    assert.deepEqual(a.finish(),b.finish());
    for(const k of ['u','v','vm'])assert.deepEqual(a[k],b[k]);
  }
});
test('unfinished, duplicate, malformed or failed batches do not partially commit',async()=>{
  const b=make(),factor=b.factorCopy();
  b.load[2]=3;b.begin(true);
  const p=b.port([[11,1]]);
  assert.throws(()=>p.speed());assert.throws(()=>p.effective);assert.throws(()=>p.apply(1));
  assert.throws(()=>b.finish());assert.throws(()=>b.begin());
  await assert.rejects(b.resolveBatch(()=>{throw Error('offline');}));
  await assert.rejects(b.resolveBatch(()=>new Float64Array(1)));
  await assert.rejects(b.resolveBatch(x=>x.fill(NaN)));
  assert.throws(()=>solveShellBatch(factor,new Float64Array(1)));
  assert.throws(()=>solveShellBatch({...factor,version:'old'},new Float64Array(factor.N)));
  const task=b.resolveBatch(data=>solveShellBatch(factor,data));
  assert.throws(()=>b.port([[2,1]]));await assert.rejects(b.resolveBatch(()=>null));
  await task;
  assert.ok(p.effective>0);
  b.finish();
  assert.throws(()=>p.speed());
});
