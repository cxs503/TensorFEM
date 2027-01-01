// Shared transverse plate. Reference coordinates, SI, positive w down.
// P1 triangles and linearized changes of dihedral as in shell.mjs.
// A link bounds up to two triangles. Its damage is imposed by the caller.
export const version='tensorfem.cracked-sheet-cpu/2';
export function sheet({nodes,links,faces,ligaments=null,incremental=true,skyline=true,E,h,nu=.3,density,water,gravity=9.80665,dt,alpha=0}){
  if(![E,h,nu,density,water,gravity,dt,alpha].every(Number.isFinite)||
     Math.min(E,h,density,gravity,dt)<=0||water<=density||nu<=-1||nu>=.5||alpha<0||
     !nodes.length||!faces.length)throw RangeError('sheet inputs');
  if(typeof incremental!=='boolean'||typeof skyline!=='boolean')throw RangeError('sheet refactor');
  const N=nodes.length,vec=()=>new Float64Array(N);
  const D=E*h**3/(12*(1-nu*nu)),draft=h*density/water,free=h-draft;
  const mass=vec(),bed=vec(),fixed=new Uint8Array(N),inactive=new Uint8Array(N);
  const w=vec(),v=vec(),trial=vec(),impulse=vec(),stress=new Float64Array(links.length);
  nodes.forEach(({x,y,area,fixed:clamp},i)=>{
    if(![x,y,area].every(Number.isFinite)||area<=0)throw RangeError('sheet node');
    mass[i]=density*h*area;bed[i]=water*gravity*area;fixed[i]=clamp?1:0;
  });
  const key=(i,j)=>Math.min(i,j)*N+Math.max(i,j),edges=new Map();
  const valid=i=>Number.isInteger(i)&&i>=0&&i<N;
  links.forEach(([i,j],id)=>{
    if(!valid(i)||!valid(j)||i===j||edges.has(key(i,j)))throw RangeError('sheet link');
    edges.set(key(i,j),{i,j,id,sides:[]});
  });
  for(const [i,j,k] of faces){
    const sides=[edges.get(key(i,j)),edges.get(key(j,k)),edges.get(key(k,i))];
    if(!valid(i)||!valid(j)||!valid(k)||sides.some(e=>!e))throw RangeError('sheet face');
    sides.forEach((e,l)=>{
      const {x,y}=nodes[e.i],dx=nodes[e.j].x-x,dy=nodes[e.j].y-y;
      const a=[k,i,j][l],u=nodes[a].x-x,t=nodes[a].y-y;
      const L=Math.hypot(dx,dy),height=(dx*t-dy*u)/L;
      if(!(Math.abs(height)>1e-8)||e.sides.length>=2||e.sides[0]?.height*height>0)
        throw RangeError('degenerate or folded sheet');
      e.sides.push({a,height,f:(dx*u+dy*t)/(L*L),L,ids:sides.map(s=>s.id)});
    });
  }
  const hinges=[];
  // Keep fill local for long ice channels. All public indices stay unchanged.
  const order=nodes.map((_,i)=>i).sort((i,j)=>nodes[j].x-nodes[i].x||nodes[i].y-nodes[j].y);
  const rank=new Int32Array(N);
  order.forEach((i,j)=>rank[i]=j);
  let bw=1;
  for(const {id,i,j,sides} of edges.values())if(sides.length===2){
    const [a,b]=sides,L=a.L;
    const A=1/Math.abs(a.height),B=1/Math.abs(b.height),distance=.5*(1/A+1/B);
    const ids=[i,j,a.a,b.a],r=ids.map(i=>rank[i]);
    bw=Math.max(bw,Math.max(...r)-Math.min(...r)+1);
    const g=[-(1-a.f)*A-(1-b.f)*B,-a.f*A-b.f*B,A,B];
    const deps=[...new Set([...a.ids,...b.ids])];
    hinges.push({id,ids,g,r,deps,L,k:D*L/distance,scale:1,off:false,old:0});
  }
  // A two-node ligament can persist after losing its last bending
  // stencil. Seat the independent transverse spring at zero opening
  // exactly at that instant. No elastic work is introduced at activation.
  const shear=new Float64Array(links.length),bridges=[],support=new Int32Array(links.length);
  if(ligaments){
    if(ligaments.length!==links.length||ligaments.some(k=>!(k>0&&Number.isFinite(k))))throw RangeError('ligament stiffness');
    for(const e of hinges)for(const k of e.deps)support[k]++;
    for(const [i,j] of links)bw=Math.max(bw,1+Math.abs(rank[i]-rank[j]));
  }
  // One stencil can depend on up to five candidate cuts. A previously
  // accepted cut in this same sweep consumes the whole stencil once.
  const incident=links.map(()=>[]),slips=new Array(links.length);
  for(const e of hinges)for(const id of e.deps)incident[id].push(e);
  function cutEnergy(id,isCut=()=>false){
    if(open||!Number.isInteger(id)||id<0||id>=links.length||typeof isCut!=='function')
      throw RangeError('invalid sheet cut');
    if(isCut(id))return 0;
    let released=0;
    for(const e of incident[id])if(e.scale&&!e.off&&!e.deps.some(isCut))
      released+=.5*e.k*e.scale*angle(e)**2;
    const b=slips[id];
    if(b&&b.scale&&!b.off)released+=.5*b.k*b.scale*(w[b.j]-w[b.i]-b.ref)**2;
    return released;
  }
  // Optional local strain release at fixed displacement before begin().
  // Kick parallel to the strain gradient. A four-node hinge gradient
  // annihilates constant and linear w, preserving transverse momentum
  // and its first moments on a free stencil. Fixed nodes carry reactions.
  function rebound(id,isCut,fraction){
    if(!(Number.isFinite(fraction)&&fraction>=0&&fraction<=1)||open||
       typeof isCut!=='function'||!Number.isInteger(id)||id<0||id>=links.length)
      throw RangeError('invalid strain release');
    let total=0;
    const kick=(ids,g,angle,k)=>{
      if(!angle||!k||!fraction)return;
      const target=fraction*.5*k*angle*angle;
      let inv=0,speed=0;
      for(let l=0;l<ids.length;l++){
        const i=ids[l];
        if(fixed[i])continue;
        inv+=g[l]*g[l]/mass[i];speed+=g[l]*v[i];
      }
      if(!inv)return;
      // Choose the root aligned with the velocity projection to avoid
      // a finite reversal as the available energy tends to zero.
      const J=(Math.sign(speed)||-Math.sign(angle))*2*target/
        (Math.abs(speed)+Math.sqrt(speed*speed+2*inv*target));
      for(let l=0;l<ids.length;l++){
        const i=ids[l];
        if(fixed[i])continue;
        const old=v[i];v[i]+=J*g[l]/mass[i];
        total+=.5*mass[i]*(v[i]-old)*(v[i]+old);
      }
    };
    for(const e of incident[id])if(e.scale&&!e.off&&!e.deps.some(isCut))
      kick(e.ids,e.g,angle(e),e.k*e.scale);
    const b=slips[id];
    if(b&&b.scale&&!b.off&&!isCut(id))kick([b.i,b.j],[-1,1],w[b.j]-w[b.i]-b.ref,b.k*b.scale);
    return total;
  }
  function enable(id){
    const [i,j]=links[id];
    bridges.push({i,j,id,k:ligaments[id],ref:w[j]-w[i],scale:1-history[id],off:false,old:0});
    slips[id]=bridges.at(-1);stats.bridges++;
    dirty=Math.min(dirty,rank[i],rank[j]);
  }
  const stats={returned_J:0,factorRows:0,bridges:0,nodes:N,triangles:faces.length,hinges:hinges.length,activeHinges:hinges.length,
    steps:0,factors:0,responses:0,work_J:0,damping_J:0,algorithmic_J:0,fracture_J:0,
    kinetic_J:0,bed_J:0,strain_J:0,exportKinetic_J:0,exportBed_J:0,exportStrain_J:0,
    residual_J:0,maxResidual_J:0,retired:0,bandwidth:bw};
  const A=new Float64Array(N*bw),columns=new Map(),history=new Float64Array(links.length);
  // Profile Cholesky. Entries left of a row's first structural nonzero
  // stay zero through ordered elimination. Recompute only changed rows.
  const width=new Int32Array(N);
  let open=false,generation=0,dirty=0;
  if(ligaments)for(let i=0;i<links.length;i++)if(!support[i])enable(i);
  function factor(){
    // Reverse longitudinal ordering puts early bow damage near the
    // bottom-right. Cholesky rows before the first modified index are
    // independent of the remaining rows. Reassemble the complete suffix
    // in the same order, including all couplings to the retained prefix.
    const first=incremental?dirty:0;
    A.fill(0,first*bw);columns.clear();stats.factors++;stats.factorRows+=N-first;
    for(let k=first;k<N;k++){
      const i=order[k];
      A[k*bw]=fixed[i]||inactive[i]?1:mass[i]*(1+dt*alpha)+bed[i]*dt*dt;
    }
    for(const e of hinges)if(e.scale&&!e.off){
      const {ids,r,g}=e,k=dt*dt*e.k*e.scale;
      for(let i=0;i<4;i++)if(r[i]>=first&&!fixed[ids[i]])
        for(let j=0;j<4;j++)if(!fixed[ids[j]]&&r[j]<=r[i])
          A[r[i]*bw+r[i]-r[j]]+=k*g[i]*g[j];
    }
    for(const e of bridges)if(!e.off&&e.scale){
      const {i,j}=e,k=dt*dt*e.k*e.scale,a=rank[i],b=rank[j];
      if(a>=first&&!fixed[i])A[a*bw]+=k;
      if(b>=first&&!fixed[j])A[b*bw]+=k;
      if(Math.max(a,b)>=first&&!fixed[i]&&!fixed[j])A[Math.max(a,b)*bw+Math.abs(a-b)]-=k;
    }
    for(let i=first;i<N;i++){
      let lo=Math.max(0,i-bw+1);
      if(skyline)while(lo<i&&!A[i*bw+i-lo])lo++;
      width[i]=i-lo;
      for(let j=lo;j<=i;j++){
        let x=A[i*bw+i-j];
        for(let k=Math.max(lo,j-width[j]);k<j;k++)x-=A[i*bw+i-k]*A[j*bw+j-k];
        if(i===j&&!(x>0))throw Error('sheet factor');
        A[i*bw+i-j]=i===j?Math.sqrt(x):x/A[j*bw];
      }
    }
    dirty=N;
  }
  const tmp=vec();
  function solve(x,first=0){
    if(first)tmp.fill(0,0,first);
    for(let i=first;i<N;i++){
      let value=x[order[i]];
      for(let j=1;j<=width[i];j++)value-=A[i*bw+j]*tmp[i-j];
      tmp[i]=value/A[i*bw];
    }
    for(let i=N-1;i>=0;i--){
      const value=tmp[i]/A[i*bw];
      x[order[i]]=value;
      for(let j=1;j<=width[i];j++)tmp[i-j]-=A[i*bw+j]*value;
    }
    return x;
  }
  function angle({ids:q,g}){
    return w[q[0]]*g[0]+w[q[1]]*g[1]+w[q[2]]*g[2]+w[q[3]]*g[3];
  }
  const clip=x=>Math.max(-draft,Math.min(x,free));
  function potential(i,x){
    const u=clip(x);
    return bed[i]*u*(x-.5*u);
  }
  function begin(damage,external=null,returns=null){
    if(external&&(external.length!==N||!external.every(Number.isFinite)))throw RangeError('nodal loads');
    if(open||damage.length!==history.length)throw RangeError('sheet step');
    let changed=false;
    for(let j=0;j<history.length;j++){
      if(!(damage[j]>=history[j]&&damage[j]<=1))throw RangeError('irreversible damage');
      if(damage[j]!==history[j])changed=true;
    }
    if(returns!=null&&!Array.isArray(returns))throw RangeError('invalid returns');
    if(returns?.length){
      const used=new Set();
      for(const {id,fraction} of returns){
        if(!Number.isInteger(id)||id<0||id>=history.length||history[id]!==0||damage[id]!==1||
           used.has(id)||!Number.isFinite(fraction)||fraction<0||fraction>1)throw RangeError('invalid cut return');
        used.add(id);
      }
      used.clear();
      for(const {id,fraction} of returns){
        stats.returned_J+=rebound(id,k=>used.has(k),fraction);
        used.add(id);
      }
    }
    if(changed)history.set(damage);
    open=true;generation++;impulse.fill(0);
    for(let i=0;i<N;i++)
      trial[i]=inactive[i]||fixed[i]?0:mass[i]*v[i]-dt*bed[i]*clip(w[i]);
    if(external)for(let i=0;i<N;i++)if(!inactive[i]&&!fixed[i]){
      impulse[i]=dt*external[i];trial[i]+=impulse[i];
    }
    for(const e of hinges)if(e.scale&&!e.off){
      const a=e.old=angle(e);
      if(changed){
        let s=1;
        for(const id of e.deps)s=Math.min(s,1-damage[id]);
        if(s!==e.scale){
          stats.fracture_J+=.5*e.k*(e.scale-s)*a*a;
          if(!s){
            stats.activeHinges--;
            if(ligaments)for(const id of e.deps)if(!--support[id]&&history[id]<1)enable(id);
          }
          dirty=Math.min(dirty,e.r[0],e.r[1],e.r[2],e.r[3]);e.scale=s;
        }
      }
      const f=dt*e.scale*e.k*a;
      for(let l=0;l<4;l++)if(!fixed[e.ids[l]])trial[e.ids[l]]-=e.g[l]*f;
    }
    for(const e of bridges)if(!e.off&&e.scale){
      const {i,j,k,id}=e,a=e.old=w[j]-w[i]-e.ref,scale=1-history[id];
      if(scale!==e.scale){
        stats.fracture_J+=.5*k*(e.scale-scale)*a*a;
        e.scale=scale;dirty=Math.min(dirty,rank[i],rank[j]);
      }
      if(!fixed[i])trial[i]+=dt*k*scale*a;
      if(!fixed[j])trial[j]-=dt*k*scale*a;
    }
    if(dirty<N)factor();
    solve(trial);
  }
  // Signed nodal velocity port. A shared trial vector includes the
  // off-diagonal response to impulses at every other contact this step.
  function port(i,c=1){
    if(!open||!valid(i)||inactive[i]||fixed[i]||!Number.isFinite(c))throw RangeError('sheet port');
    let col=columns.get(i);
    if(!col){
      col=vec();col[i]=1;solve(col,skyline?rank[i]:0);columns.set(i,col);stats.responses++;
    }
    const token=generation;
    const check=()=>{if(!open||token!==generation)throw Error('expired sheet port');};
    return {effective:col[i]*c*c,
      speed(){check();return trial[i]*c;},
      apply(J){
        check();if(!Number.isFinite(J))throw RangeError('sheet impulse');
        const f=J*c;impulse[i]+=f;
        for(let k=0;k<N;k++)trial[k]+=col[k]*f;
      }
    };
  }
  function balance(){
    const z=stats;
    z.residual_J=z.work_J+z.returned_J-z.damping_J-z.algorithmic_J-z.fracture_J-
      z.kinetic_J-z.bed_J-z.strain_J-z.exportKinetic_J-z.exportBed_J-z.exportStrain_J;
    if(!Number.isFinite(z.residual_J))throw Error('sheet energy');
    z.maxResidual_J=Math.max(z.maxResidual_J,Math.abs(z.residual_J));
  }
  // When the elastic diagonal dominates the inertial one, cancellation
  // in the assembled system can affect nearly rigid modes. Recompute
  // the residual from element forces, not from the energy ledger.
  const stiff=hinges.some(e=>e.ids.some((i,l)=>dt*dt*e.k*e.g[l]**2>64*mass[i]))||
    (ligaments&&links.some(([i,j],id)=>dt*dt*ligaments[id]>64*Math.min(mass[i],mass[j])));
  const correction=stiff?vec():null;
  function refine(){
    for(let i=0;i<N;i++)correction[i]=inactive[i]||fixed[i]?0:impulse[i]-
      mass[i]*(trial[i]-v[i]+dt*alpha*trial[i])-dt*bed[i]*(clip(w[i])+dt*trial[i]);
    for(const e of hinges)if(e.scale&&!e.off){
      let a=e.old;
      for(let l=0;l<4;l++)a+=dt*trial[e.ids[l]]*e.g[l];
      const f=dt*e.scale*e.k*a;
      for(let l=0;l<4;l++)if(!fixed[e.ids[l]])correction[e.ids[l]]-=e.g[l]*f;
    }
    for(const e of bridges)if(!e.off&&e.scale){
      const {i,j,k,scale,old}=e,f=dt*k*scale*(old+dt*(trial[j]-trial[i]));
      if(!fixed[i])correction[i]+=f;
      if(!fixed[j])correction[j]-=f;
    }
    solve(correction);
    for(let i=0;i<N;i++)trial[i]+=correction[i];
  }
  function finish(){
    if(!open)throw Error('begin sheet first');
    if(stiff)refine();
    open=false;stats.steps++;
    let kinetic=0,foundation=0,strain=0,numerical=0,work=0;
    for(let i=0;i<N;i++)if(!inactive[i]&&!fixed[i]){
      const y=trial[i],x=w[i],dx=dt*y,u=x+dx,p=potential(i,u);
      kinetic+=.5*mass[i]*y*y;foundation+=p;work+=impulse[i]*y;
      // Tangent stabilization at a clipped buoyancy limit. Its work
      // minus the independently integrated hydrostatic potential.
      numerical+=.5*mass[i]*(y-v[i])**2+bed[i]*(clip(x)+dx)*dx-(p-potential(i,x));
      w[i]=u;v[i]=y;
    }
    stress.fill(0);
    for(const e of hinges)if(e.scale&&!e.off){
      const a=angle(e),k=.5*e.scale*e.k;
      strain+=k*a*a;numerical+=k*(a-e.old)**2;
      // Effective (undamaged) fibre stress for the damage driver.
      stress[e.id]=6*e.k*a/(e.L*h*h);
    }
    shear.fill(0);
    for(const e of bridges)if(!e.off&&e.scale){
      const a=w[e.j]-w[e.i]-e.ref,k=.5*e.scale*e.k;
      strain+=k*a*a;numerical+=k*(a-e.old)**2;
      shear[e.id]=-e.k*a;
    }
    stats.kinetic_J=kinetic;stats.bed_J=foundation;stats.strain_J=strain;
    stats.work_J+=work;stats.damping_J+=2*dt*alpha*kinetic;stats.algorithmic_J+=numerical;
    balance();
  }
  function release(indices){
    if(open||!stats.steps||!indices.length||new Set(indices).size!==indices.length||
       indices.some(i=>!valid(i)||fixed[i]||inactive[i]))throw RangeError('sheet release');
    const set=new Set(indices),modes=[];
    for(const e of hinges)if(e.scale&&!e.off&&e.ids.some(i=>set.has(i))){
      if(!e.ids.every(i=>set.has(i)))throw RangeError('release crosses live element');
      modes.push(e);
    }
    let kinetic=0,foundation=0,strain=0;
    const stored=[];
    for(const e of bridges)if(!e.off&&e.scale&&set.has(e.i)!==set.has(e.j))
      throw RangeError('release crosses live ligament');
    for(const e of bridges)if(!e.off&&e.scale&&set.has(e.i)){
      const a=w[e.j]-w[e.i]-e.ref,energy=.5*e.scale*e.k*a*a;
      stored.push({id:e.id,vertical:-a,energy});strain+=energy;
      e.off=true;shear[e.id]=0;
    }
    for(const i of indices){
      kinetic+=.5*mass[i]*v[i]**2;foundation+=potential(i,w[i]);inactive[i]=1;dirty=Math.min(dirty,rank[i]);
    }
    for(const e of modes){
      const a=angle(e),energy=.5*e.scale*e.k*a*a;
      stored.push({id:e.id,angle:a,energy});strain+=energy;
      e.off=true;stats.activeHinges--;stress[e.id]=0;
    }
    stats.kinetic_J-=kinetic;stats.bed_J-=foundation;stats.strain_J-=strain;
    stats.exportKinetic_J+=kinetic;stats.exportBed_J+=foundation;stats.exportStrain_J+=strain;
    stats.retired+=indices.length;balance();
    return {kinetic,foundation,strain,stored};
  }
  return {w,v,stress,shear,stats,begin,port,finish,release,potential,cutEnergy};
}
