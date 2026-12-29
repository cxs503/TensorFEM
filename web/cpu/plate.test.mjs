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
