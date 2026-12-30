// Isolate time stepping from assembly, meshing, contacts and drawing.
// Optional second implementation must expose the v2 shell API.
import {shell} from './shell.mjs';
import {pathToFileURL} from 'node:url';
import {cpus} from 'node:os';
import assert from 'node:assert/strict';
const nodes=[],faces=[];
for(let i=0;i<=24;i++)for(let k=0;k<12;k++){
  const j=i*12+k,t=i*12+(k+1)%12;
  nodes.push([i*5,10*Math.cos(k*Math.PI/6),8*Math.sin(k*Math.PI/6)]);
  if(i)faces.push([j-12,t-12,j],[t-12,t,j]);
}
const init=fn=>fn({nodes,faces,E:210e9,t:.018,bending:100,dt:.0025,damping:3,mass:2e7});
const current=init(shell),old=process.argv[2]?init((await import(pathToFileURL(process.argv[2]))).shell):null;
function run(q){
  const start=performance.now();
  let s;
  for(let i=0;i<250;i++){
    q.load[6]=Math.cos(i*.01)*1e4;
    q.begin();
    const p=q.port([[770,1],[753,.5]]);
    p.apply(10-p.speed());
    s=q.finish();
  }
  return {ms:performance.now()-start,vm:s.peak};
}
const timings=[],reference=[];
for(let i=0;i<7;i++){
  if(old&&i%2===0)reference.push(run(old).ms);
  timings.push(run(current).ms);
  if(old){
    if(i%2)reference.push(run(old).ms);
    for(const field of ['u','v','vm'])assert.deepEqual(current[field],old[field]);
  }
}
const median=times=>times.slice(2).sort((a,b)=>a-b)[2];
console.log(JSON.stringify({node:process.version,cpu:cpus()[0].model,timings,reference,
  median:median(timings),old:median(reference),peak:Math.max(...current.vm)}));
