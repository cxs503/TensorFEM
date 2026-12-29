import test from 'node:test';
import assert from 'node:assert/strict';
import {floatingStrip} from './beam.mjs';
const settings={E:1.4e9,h:.6,length:18,widths:Array(16).fill(8)};
test('free beam vertical reaction and moment reproduce unit edge load',()=>{
  const {u,support,stress,station}=floatingStrip(settings);
  assert.ok(Math.abs(support-1)<1e-8&&stress>0&&station>0&&station<18);
  let moment=0;
  const l=18/16;
  for(let i=0;i<16;i++)for(const [t,w] of [[.5,8/18],[.5-Math.sqrt(.15),5/18],[.5+Math.sqrt(.15),5/18]]){
    const f=u[2*i]*(1-3*t*t+2*t**3)+l*u[2*i+1]*t*(1-t)**2+
      u[2*i+2]*t*t*(3-2*t)+u[2*i+3]*l*t*t*(t-1);
    moment+=f*w*l*8*989*9.80665*(i+t)*l;
  }
  assert.ok(Math.abs(moment)<1e-7);
});
test('variable sections, stiffening, mesh refinement and invalid inputs',()=>{
  const coarse=floatingStrip(settings),fine=floatingStrip({...settings,widths:Array(64).fill(8)});
  assert.ok(Math.abs(coarse.compliance/fine.compliance-1)<.001);
  assert.ok(coarse.flexure>0&&coarse.flexure<coarse.compliance);
  assert.ok(Math.abs(coarse.rigid-4/(989*9.80665*8*18))<1e-13);
  const varied=floatingStrip({...settings,widths:settings.widths.map((x,i)=>x+i)});
  assert.ok(Math.abs(varied.support-1)<1e-8&&varied.compliance<coarse.compliance);
  assert.throws(()=>floatingStrip({...settings,h:0}));
  assert.throws(()=>floatingStrip({...settings,widths:[3,-1]}));
});
test('short fragments retain physical reactions and bending response',()=>{
  const r=floatingStrip({...settings,length:.4,h:1.2,widths:Array(24).fill(16)});
  assert.ok(Math.abs(r.support-1)<1e-11&&r.flexure>0&&r.stress>0);
});
