import test from 'node:test';
import assert from 'node:assert/strict';
import {plate} from './plate.mjs';
const make=n=>plate({n,E:1.4e9,h:.55,foundation:989*9.80665});
test('unit force, both consistent bed moments, mirror and domain',()=>{
  const p=make(12);
  assert.ok(Math.abs(p.support-1)<1e-8&&Math.hypot(p.mx,p.my)<1e-8);
  const l=p.sample(3,2),r=p.sample(3,-2);
  assert.ok(Math.abs(l.w-r.w)<1e-14&&Math.abs(l.xx-r.xx)<1e-8&&Math.abs(l.xy+r.xy)<1e-8);
  assert.ok(l.w>0&&p.peak>0&&p.sample(-1,2)===null);
  assert.throws(()=>make(0));
});
test('regularized load compliance converges; peak stress is a separate check',()=>{
  const [a,b,c]=[6,12,24].map(make);
  assert.ok(a.compliance<b.compliance&&b.compliance<c.compliance);
  assert.ok((c.compliance-b.compliance)<(b.compliance-a.compliance));
  assert.ok((c.compliance-b.compliance)/c.compliance<.02);
});

const dynamic=(n,dt,alpha=5)=>make(n).dynamic({density:906,dt,alpha});
test('free plate uniform mode satisfies the independently integrated vertical momentum equation',()=>{
  const error=dt=>{
    const p=dynamic(6,dt,0).patch(),mass=906*.55*24*48,k=989*9.80665*24*48;
    const load=1e5,time=.1;
    let w=0,v=0;
    for(let i=0;i<Math.round(time/dt);i++){
      p.advance(load);
      const speed=(p.mean-w)/dt;
      assert.ok(Math.abs(mass*(speed-v)/dt+k*p.mean-load)<1e-4);
      v=speed;w=p.mean;
    }
    return Math.abs(w-load/k*(1-Math.cos(time*Math.sqrt(k/mass))));
  };
  const errors=[.005,.0025,.00125].map(error);
  assert.ok(errors[0]>1.9*errors[1]&&errors[1]>1.9*errors[2],errors.join(','));
});
test('plate impulse response, free decay, input work and independent patch histories',()=>{
  const d=dynamic(12,.0025),p=d.patch(),other=d.patch();
  assert.throws(()=>p.finish(0));assert.throws(()=>p.advance(NaN));
  assert.throws(()=>dynamic(6,0));assert.throws(()=>dynamic(6,.001,-1));
  let last=0;
  for(let i=0;i<100;i++){
    const J=i<40?250:0,v=p.predict();
    assert.throws(()=>p.predict());
    p.finish(J);
    assert.ok(Math.abs(v+J*d.effective-p.speed)<1e-11);
    const energy=p.strain+p.kinetic;
    assert.ok(energy>0&&energy+p.dissipation<=p.work+1e-7);
    if(i>=40)assert.ok(energy<last);
    if(i===39){
      assert.ok(Math.abs(p.w-.03100085573)<1e-10&&Math.abs(p.peak-412448.4645)<.001);
      assert.ok(Math.abs(p.work-p.w*1e5)<1e-8);
    }
    last=energy;
  }
  assert.ok(other.advance(0).w===0&&other.sample(0,0).speed===0);
});
test('damped edge response tends to the static finite-element solution',()=>{
  const q=make(6),p=q.dynamic({density:906,dt:.02,alpha:6}).patch();
  for(let i=0;i<400;i++)p.advance(1e5);
  assert.ok(Math.abs(p.w/(q.compliance*1e5)-1)<1e-6&&Math.abs(p.peak/(q.peak*1e5)-1)<1e-6);
});
