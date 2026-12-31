import test from 'node:test';
import assert from 'node:assert/strict';
import {sheet} from './sheet.mjs';
const opts={E:1.4e9,h:.55,density:906,water:989,dt:.0025};
const {E,h,density,water,dt}=opts,D=E*h**3/(12*(1-.3**2));
const close=(a,b,t=1e-8)=>assert.ok(Math.abs(a-b)<t,[a,b].join(' vs '));
function mesh(n=1){
  const nodes=[],faces=[],links=[],seen=new Set();
  for(let j=0;j<=n;j++)for(let i=0;i<=n;i++)nodes.push({x:i/n,y:j/n,area:1/(n+1)**2});
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){
    const a=j*(n+1)+i,b=a+1,c=a+n+1,d=c+1;
    faces.push([a,b,c],[b,c,d]);
    for(const pair of [[a,b],[a,c],[b,c],[b,d],[c,d]]){
      const id=pair.join(',');
      if(!seen.has(id)){seen.add(id);links.push(pair);}
    }
  }
  return {nodes,faces,links};
}
const make=(props={})=>sheet({...opts,...mesh(),...props});
const state=new Float64Array(5);
test('two simultaneous ports match the rank-one inverse, work includes the cross response',()=>{
  const m=make(),a=(density*h+dt**2*water*9.80665)/4,k=dt**2*2*D;
  // g = sqrt(2) [1,-1,-1,1]. Sherman-Morrison correction.
  const b=2*k/(a*(a+8*k));
  m.begin(state);
  const x=m.port(0),y=m.port(2);
  close(x.effective,1/a-b);x.apply(27);close(y.speed(),27*b);
  y.apply(-4);close(x.speed(),27*(1/a-b)-4*b);m.finish();
  close(m.stats.work_J,27*m.v[0]-4*m.v[2]);close(m.stats.maxResidual_J,0);
  assert.throws(()=>x.speed());assert.throws(()=>m.finish());
});
test('cylindrical bending has the strip energy and converges as the edge strip shrinks',()=>{
  const errors=[];
  for(const n of [2,4,8]){
    const q=mesh(n),m=make(q),curvature=.01;
    // Prescribe a quadratic initial field and inspect the dissipated
    // strain on a full cut at fixed displacement, before any update.
    q.nodes.forEach(({x},i)=>m.w[i]=curvature*x*x/2);
    m.begin(q.links.map(()=>1));
    const exact=.5*D*curvature**2;
    close(m.stats.fracture_J,exact*(1-1/n),1e-6);
    errors.push(exact-m.stats.fracture_J);
    const rigid=make(q);
    q.nodes.forEach(({x,y},i)=>rigid.w[i]=.03*x+.02*y-.01);
    rigid.begin(q.links.map(()=>1));close(rigid.stats.fracture_J,0);
  }
  close(errors[0]/errors[1],2);close(errors[1]/errors[2],2);
});
test('partial damage and full release remove stored stiffness once, never create energy',()=>{
  const m=make({alpha:1.5}),d=state.slice();
  m.begin(d);m.port(0).apply(45);m.finish();
  const U=m.stats.strain_J;
  assert.throws(()=>m.release([0]));
  d[2]=.3;m.begin(d);m.finish();close(m.stats.fracture_J,U*.3);
  assert.throws(()=>m.begin(state));const before=m.stats.strain_J;
  const out=m.release([0,1,2,3]);
  close(out.strain,before);assert.ok(before>0&&out.stored.length===1);
  assert.throws(()=>m.release([0]));
  m.begin(d);assert.throws(()=>m.port(1));m.finish();close(m.stats.maxResidual_J,0);
});
test('a cracked stencil has no cross influence and an unsupported ligament seats without a jump',()=>{
  for(const ligaments of [null,Array(5).fill(1e6)]){
    const m=make({ligaments}),d=state.slice();
    m.begin(d);m.port(0).apply(3);m.finish();
    const strain=m.stats.strain_J;
    d[0]=d[1]=1;m.begin(d);close(m.stats.fracture_J,strain);
    const p=m.port(1),speed=p.speed();m.port(0).apply(20);close(p.speed(),speed);
    p.apply(4);m.finish();
    assert.equal(m.stats.activeHinges,0);
    assert.equal(m.stats.bridges,ligaments?3:0);
    if(ligaments)assert.throws(()=>m.release([2]));
    m.release([0]);const out=m.release([1,2,3]);
    assert.equal(out.stored.length,ligaments?3:0);close(m.stats.maxResidual_J,0);
  }
});
test('fully submerged and dry hydrostatics saturate and account for numerical loss',()=>{
  const m=make(),d=state.map(()=>1);
  for(const sign of [1,-1]){
    const grad=(m.potential(0,sign+.01)-m.potential(0,sign))/.01;
    close(grad,(sign>0?water-density:-density)*9.80665*h/4);
  }
  for(let j=0;j<400;j++){
    m.begin(d);m.port(0).apply(j<60?150:j<180?-150:0);m.finish();
    assert.ok(m.stats.algorithmic_J>=0);
  }
  close(m.stats.maxResidual_J,0,1e-6);
});
test('reject invalid step, degenerate topology and healing',()=>{
  assert.throws(()=>make({dt:0}));assert.throws(()=>make({faces:[[1,2,1]]}));
  assert.throws(()=>make({links:[]}));assert.throws(()=>make({ligaments:[1]}));
  const m=make();assert.throws(()=>m.begin([0]));assert.throws(()=>m.begin(state.map(()=>NaN)));
  m.begin(state);assert.throws(()=>m.begin(state));assert.throws(()=>m.port(4));m.finish();
});
test('suffix factorization matches full assembly under growing cracks, bridges and retirement',()=>{
  const q=mesh(8),d=q.links.map(()=>0),ligaments=d.map(()=>2e6);
  const makeModel=incremental=>make({...q,ligaments,incremental,alpha:5});
  const a=makeModel(true),b=makeModel(false);
  for(let j=0;j<50;j++){
    if(j<40)d[j%10]=Math.min(1,d[j%10]+.25);
    for(const m of [a,b]){
      m.begin(d);m.port(1).apply(5);m.port(22,-.3).apply(2);m.finish();
      if(j===42)m.release([0]);
    }
    assert.deepEqual(a.w,b.w);assert.deepEqual(a.v,b.v);assert.deepEqual(a.shear,b.shear);
    close(a.stats.maxResidual_J,0);
  }
  assert.ok(a.stats.factorRows<b.stats.factorRows);
});
