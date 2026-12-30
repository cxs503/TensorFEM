// TensorFEM free, orientable triangulated shell, SI, infinitesimal motion.
// CST plane stress and discrete Kirchhoff bending by change in dihedral.
// Three translational DOFs per vertex. Dynamic inertia relief on all six
// mass-orthogonal rigid modes; no artificial clamps or diagonal springs.
export const version='tensorfem.tri-shell-cpu/4';
const sub=(a,b)=>a.map((v,k)=>v-b[k]);
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a];
const norm=a=>Math.sqrt(dot(a,a));
const unit=a=>a.map(x=>x/norm(a));
function factorSolve({N,W,R,Rt,column,lo,hi},x){
  for(let i=0;i<N;i++){
    let a=x[i];
    for(let j=lo[i],p=i*W+i-j;j<i;j++,p--)a-=R[p]*x[j];
    x[i]=a/R[i*W];
  }
  for(let i=N-1;i>=0;i--){
    let a=x[i];
    for(let j=i+1,p=column[i];j<=hi[i];j++,p++)a-=Rt[p]*x[j];
    x[i]=a/R[i*W];
  }
}

// A column is one independent right-hand side of the same condensed
// elastic operator. No shell state changes in this routine.
export function solveShellBatch(factor,data){
  if(factor?.version!==version||!Number.isInteger(factor.N)||factor.N<1||
    !(data instanceof Float64Array)||!data.length||data.length%factor.N)
    throw RangeError('invalid shell batch');
  const n=factor.N;
  for(let i=0;i<data.length;i+=n)factorSolve(factor,data.subarray(i,i+n));
  return data;
}
export function shell({nodes,faces,dt,mass,E,nu=.3,t,bending=1,damping=0,members=[]}){
  if(![dt,mass,E,nu,t,bending,damping].every(Number.isFinite)||nu<=-1||nu>=.5||
    Math.min(dt,mass,E,t,bending)<=0||damping<0||!nodes.length||!faces.length||
    nodes.some(v=>v.length!==3||!v.every(Number.isFinite)))throw RangeError('shell input');
  const N=3*nodes.length,vec=()=>new Float64Array(N),M=vec(),edges=new Map();
  const C=E/(1-nu*nu),D=C*t**3*bending/12;
  let area=0,band=0;
  const span=ids=>{band=Math.max(band,3*(Math.max(...ids)-Math.min(...ids))+2);};
  const triangles=faces.map((ids,index)=>{
    if(ids.length!==3||ids.some(i=>!Number.isInteger(i)||!nodes[i]))throw RangeError('face');
    const [a,b,c]=ids.map(i=>nodes[i]),x=sub(b,a),y=sub(c,a),z=cross(x,y),A=norm(z)/2;
    if(!(A>1e-10))throw RangeError('degenerate face');
    const normal=unit(z),u=unit(x),v=cross(normal,u);
    const X=dot(u,y),Y=dot(v,y),l=norm(x);
    const dx=[-1/l,1/l,0],dy=[(X/l-1)/Y,-X/l/Y,1/Y];
    const B=[[],[],[]],dof=[];
    area+=A;span(ids);
    for(let j=0;j<3;j++){
      const i=ids[j],k=ids[(j+1)%3],key=i<k?i+','+k:k+','+i;
      const list=edges.get(key)??[];
      if(list.length>1||list[0]?.i===i)throw RangeError('nonmanifold or inconsistent winding');
      list.push({i,k,m:ids[(j+2)%3],normal,index});edges.set(key,list);
      for(let r=0;r<3;r++){
        const d=3*i+r;dof.push(d);M[d]+=A/3;
        B[0].push(u[r]*dx[j]);B[1].push(v[r]*dy[j]);B[2].push(v[r]*dx[j]+u[r]*dy[j]);
      }
    }
    return {dof,B,A,normal};
  });
  if(M.some(x=>x<=0))throw RangeError('unused node');
  // Straight, centroidal Euler-Bernoulli lines share shell translations.
  // For unequal spans, curvature is the transverse change in slope per
  // dual length. A joint between separate runs transfers no end couple.
  const lineMass=vec(),bars=[],joints=[],used=new Set();
  let memberMass=0;
  function mode(ids,coeff,axis,rigidity){
    span(ids);
    const dof=ids.flatMap(i=>[3*i,3*i+1,3*i+2]);
    const g=coeff.flatMap(a=>axis.map(b=>a*b));
    return {dof,g,k:rigidity};
  }
  for(const {ids,axis,A,I1,I2,c1,c2,rho} of members){
    if(!Array.isArray(ids)||ids.length<2||ids.some(i=>!Number.isInteger(i)||!nodes[i])||
       !Array.isArray(axis)||axis.length!==3||!axis.every(Number.isFinite)||
       ![A,I1,I2,c1,c2,rho].every(x=>Number.isFinite(x)&&x>0))throw RangeError('line section');
    const e=unit(sub(nodes[ids[1]],nodes[ids[0]]));
    const normal=cross(e,axis);
    if(!(norm(normal)>1e-10))throw RangeError('line axis');
    const b=unit(normal),a=cross(b,e);
    let prev,prevL;
    for(let j=1;j<ids.length;j++){
      const i=ids[j-1],k=ids[j],d=sub(nodes[k],nodes[i]),L=norm(d);
      const key=Math.min(i,k)+','+Math.max(i,k);
      if(!(L>1e-9)||dot(e,d)<=0||norm(cross(e,d))>L*1e-8||used.has(key))throw RangeError('line segment');
      used.add(key);
      const m=rho*A*L;
      memberMass+=m;
      for(let r=0;r<3;r++){lineMass[3*i+r]+=m/2;lineMass[3*k+r]+=m/2;}
      const bar=bars.length;
      bars.push({...mode([i,k],[-1/L,1/L],e,E*A*L),i,j:k,A});
      if(j>1){
        const h=(prevL+L)/2,stencil=[ids[j-2],i,k];
        const w=[1/prevL/h,-(1/prevL+1/L)/h,1/L/h];
        joints.push({left:prev,right:bar,c1,c2,I1,I2,
          strong:mode(stencil,w,a,E*I1*h),weak:mode(stencil,w,b,E*I2*h)});
      }
      prev=bar;prevL=L;
    }
  }
  if(!(mass>memberMass))throw RangeError('line mass exceeds total');
  for(let i=0;i<N;i++)M[i]=M[i]*((mass-memberMass)/area)+lineMass[i];
  const hinges=[];
  for(const pair of edges.values())if(pair.length===2){
    const [{i,k,m},{m:n}]=pair,dx=sub(nodes[k],nodes[i]),L=norm(dx);
    const ids=[i,k,m,n],g=new Float64Array(12);span(ids);
    let distance=0;
    for(let side=0;side<2;side++){
      const {normal,index}=pair[side],h=2*triangles[index].A/L;
      const f=dot(dx,sub(nodes[ids[2+side]],nodes[i]))/(L*L);
      for(let r=0;r<3;r++){
        const a=normal[r]/h;
        g[r]-=(1-f)*a;g[3+r]-=f*a;g[6+3*side+r]=a;
      }
      distance+=h*.5;
    }
    hinges.push({dof:ids.flatMap(i=>[3*i,3*i+1,3*i+2]),g,L,k:D*L/distance});
  }
  const W=band+1;
  if(N*W>8e6)throw RangeError('shell bandwidth');
  const K=new Float64Array(N*W);
  const entry=(i,j)=>i*W+i-j;
  for(const {dof,B:[x,y,z],A} of triangles){
    for(let i=0;i<9;i++)for(let j=0;j<9;j++)if(dof[i]>=dof[j])
      K[entry(dof[i],dof[j])]+=t*A*C*(x[i]*x[j]+y[i]*y[j]+nu*(x[i]*y[j]+y[i]*x[j])+.5*(1-nu)*z[i]*z[j]);
  }
  for(const {dof,g,k} of hinges)for(let i=0;i<12;i++)for(let j=0;j<12;j++)if(dof[i]>=dof[j])
    K[entry(dof[i],dof[j])]+=k*g[i]*g[j];
  function assemble({dof,g,k}){
    for(let i=0;i<dof.length;i++)for(let j=0;j<dof.length;j++)if(dof[i]>=dof[j])
      K[entry(dof[i],dof[j])]+=k*g[i]*g[j];
  }
  for(const bar of bars)assemble(bar);
  for(const {strong,weak} of joints){assemble(strong);assemble(weak);}
  const basis=[];
  for(let j=0;j<6;j++){
    const e=[0,0,0];e[j%3]=1;
    const r=vec();
    for(let i=0;i<nodes.length;i++)r.set(j<3?e:cross(e,nodes[i]),3*i);
    for(const b of basis){
      let a=0;
      for(let i=0;i<N;i++)a+=b[i]*M[i]*r[i];
      for(let i=0;i<N;i++)r[i]-=a*b[i];
    }
    let m=0;for(let i=0;i<N;i++)m+=M[i]*r[i]**2;
    if(!(m>1e-15))throw RangeError('rigid modes');
    const factor=1/Math.sqrt(m);
    for(let i=0;i<N;i++)r[i]*=factor;
    basis.push(r);
  }
  // Factor M(1+c dt) + dt^2 K once for backward Euler.
  const R=K.map(x=>x*dt*dt);
  for(let i=0;i<N;i++){
    R[i*W]+=M[i]*(1+damping*dt);
    const lo=Math.max(0,i-band);
    for(let j=lo;j<=i;j++){
      const p=entry(i,j);
      let a=R[p];
      for(let k=lo;k<j;k++)a-=R[entry(i,k)]*R[entry(j,k)];
      if(i===j&&!(a>0))throw Error('shell factorization');
      R[p]=i===j?Math.sqrt(a):a/R[j*W];
    }
  }
  const u=vec(),v=vec(),load=vec(),rhs=vec(),f=vec(),Ku=vec();
  const vm=new Float64Array(faces.length);
  // Keep diagonal and lower triangle in the original summation order.
  // Off-bandwidth zeros dominate the shell operator, especially for frames.
  const row=new Int32Array(N+1);
  for(let i=0;i<N;i++){
    row[i+1]=row[i];
    for(let j=Math.max(0,i-band);j<i;j++)if(K[entry(i,j)])row[i+1]++;
  }
  const cols=new Int32Array(row[N]),values=new Float64Array(row[N]);
  for(let i=0;i<N;i++){
    let p=row[i];
    for(let j=Math.max(0,i-band);j<i;j++)if(K[entry(i,j)]){
      cols[p]=j;values[p++]=K[entry(i,j)];
    }
  }
  const memberStress=new Float64Array(bars.length),normalForce=memberStress.slice();
  const moment1=new Float64Array(joints.length),moment2=moment1.slice();
  function strain({dof,g},q){
    let v=0;for(let i=0;i<dof.length;i++)v+=g[i]*q[dof[i]];
    return v;
  }
  function measure(q){
    Ku.fill(0);
    let peak=0,face=0,membrane=0,flexural=0,edgeMoment=0;
    for(let i=0;i<N;i++){
      let sum=Ku[i]+K[i*W]*q[i];
      for(let p=row[i];p<row[i+1];p++){
        const a=values[p],j=cols[p];sum+=a*q[j];Ku[j]+=a*q[i];
      }
      Ku[i]=sum;
    }
    for(let i=0;i<triangles.length;i++){
      const {dof,B,A}=triangles[i];
      let x=0,y=0,z=0;
      for(let j=0;j<9;j++){
        const a=q[dof[j]];x+=B[0][j]*a;y+=B[1][j]*a;z+=B[2][j]*a;
      }
      const sx=C*(x+nu*y),sy=C*(y+nu*x),tau=C*.5*(1-nu)*z;
      vm[i]=Math.sqrt(sx*sx+sy*sy-sx*sy+3*tau*tau);
      if(vm[i]>peak){peak=vm[i];face=i;}
      membrane+=.5*t*A*(x*sx+y*sy+z*tau);
    }
    for(const {dof,g,L,k} of hinges){
      let angle=0;for(let i=0;i<12;i++)angle+=g[i]*q[dof[i]];
      flexural+=.5*k*angle*angle;edgeMoment=Math.max(edgeMoment,Math.abs(k*angle/L));
    }
    let memberEnergy=0,memberPeak=0;
    for(let j=0;j<bars.length;j++){
      const b=bars[j],x=strain(b,q);
      normalForce[j]=E*b.A*x;
      memberStress[j]=E*Math.abs(x);
      memberEnergy+=.5*b.k*x*x;
    }
    for(let j=0;j<joints.length;j++){
      const {strong,weak,c1,c2,I1,I2,left,right}=joints[j];
      const x=strain(strong,q),y=strain(weak,q);
      moment1[j]=E*I1*x;moment2[j]=E*I2*y;
      memberEnergy+=.5*(strong.k*x*x+weak.k*y*y);
      // Conservative bounding box of extreme fibres in the section.
      const bend=E*(c1*Math.abs(x)+c2*Math.abs(y));
      memberStress[left]=Math.max(memberStress[left],Math.abs(normalForce[left])/bars[left].A+bend);
      memberStress[right]=Math.max(memberStress[right],Math.abs(normalForce[right])/bars[right].A+bend);
    }
    for(let i=0;i<bars.length;i++)memberPeak=Math.max(memberPeak,memberStress[i]);
    return {peak,face,membrane,flexural,edgeMoment,memberPeak,memberEnergy};
  }
  // Condense the implicit elastic system onto the active scalar contacts.
  // H is a force distribution per unit normal force, also the velocity
  // observation H^T v. All ports share the same trial velocity, including
  // off-diagonal response. No origin or rigid mass is added at a port.
  const lo=new Int32Array(N),hi=new Int32Array(N);
  for(let i=0;i<N;i++){
    let j=Math.max(0,i-band);while(j<i&&!R[entry(i,j)])j++;
    lo[i]=j;hi[i]=i;
    for(;j<i;j++)if(R[entry(i,j)])hi[j]=i;
  }
  // Pack the transpose once to avoid strided reads on every port solve.
  const column=new Int32Array(N+1);
  for(let i=0;i<N;i++)column[i+1]=column[i]+hi[i]-i;
  const Rt=new Float64Array(column[N]);
  for(let i=0;i<N;i++)for(let j=i+1;j<=hi[i];j++)Rt[column[i]+j-i-1]=R[entry(j,i)];
  const factor={version,N,W,R,Rt,column,lo,hi};
  // A caller can transfer this copy once to a trusted CPU executor.
  const factorCopy=()=>structuredClone(factor);
  let batch=null,busy=false;
  function solve(x){
    if(batch)batch.push(x);else factorSolve(factor,x);
  }
  async function resolveBatch(executor){
    if(!batch||busy)throw Error('expected one open shell batch');
    busy=true;
    try{
      const data=new Float64Array(N*batch.length);
      for(let i=0;i<batch.length;i++)data.set(batch[i],i*N);
      const result=await executor(data);
      if(!(result instanceof Float64Array)||result.length!==N*batch.length||!result.every(Number.isFinite))
        throw RangeError('invalid shell response');
      for(let i=0;i<batch.length;i++)batch[i].set(result.subarray(i*N,(i+1)*N));
      batch=null;
    }finally{busy=false;}
  }
  function project(x){
    for(const b of basis){
      let a=0;for(let i=0;i<N;i++)a+=b[i]*x[i];
      if(a!==0)for(let i=0;i<N;i++)x[i]-=a*M[i]*b[i];
    }
  }
  const prevK=vec();
  let pending=false,generation=0,previousEnergy=0;
  function begin(defer=false){
    if(pending)throw Error('unfinished shell step');
    pending=true;generation++;batch=defer?[]:null;
    f.set(load);load.fill(0);project(f);
    for(let i=0;i<N;i++)rhs[i]=dt*(f[i]-Ku[i])+M[i]*v[i];
    solve(rhs);
  }
  function port(weights){
    if(!pending||busy)throw Error('begin shell step first');
    const stamp=generation,H=vec();
    const indices=new Set();
    for(const [i,a] of weights){
      if(!Number.isInteger(i)||i<0||i>=N||!Number.isFinite(a))throw RangeError('port coefficient');
      H[i]+=a;indices.add(i);
    }
    const active=Array.from(indices).sort((a,b)=>a-b);
    const g=H.slice();project(g);
    const response=g.slice();solve(response);
    let effective;
    const check=()=>{
      if(!pending||generation!==stamp)throw Error('expired shell port');
      if(batch)throw Error('unresolved shell batch');
    };
    return {
      get effective(){
        check();
        if(effective===undefined){
          effective=0;
          for(let i=0;i<N;i++)effective+=g[i]*response[i];
        }
        return effective;
      },
      speed(){
        check();let a=0;
        for(let k=0;k<active.length;k++){const i=active[k];a+=H[i]*rhs[i];}
        return a;
      },
      apply(impulse){
        check();
        if(!Number.isFinite(impulse))throw RangeError('impulse');
        if(!impulse)return;
        const a=impulse/dt;
        for(let i=0;i<N;i++){
          rhs[i]+=impulse*response[i];f[i]+=a*g[i];
        }
      }
    };
  }
  function finish(){
    if(!pending||batch)throw Error('missing or unresolved shell step');
    pending=false;
    let maxU=0,kinetic=0,work=0,loss=0;
    prevK.set(Ku);
    for(let i=N-1;i>=0;i--){
      u[i]+=dt*rhs[i];kinetic+=.5*M[i]*rhs[i]**2;
      if(i%3===0)maxU=Math.max(maxU,Math.hypot(u[i],u[i+1],u[i+2]));
    }
    const stat=measure(u);
    let residual=0;
    for(let i=0;i<N;i++){
      const dv=rhs[i]-v[i];
      residual=Math.max(residual,Math.abs(f[i]-Ku[i]-M[i]*(dv/dt+damping*rhs[i])));
      work+=dt*rhs[i]*f[i];
      loss+=.5*(M[i]*dv*dv+dt*rhs[i]*(Ku[i]-prevK[i]));
      v[i]=rhs[i];
    }
    const drag=2*damping*dt*kinetic,energy=kinetic+stat.membrane+stat.flexural+stat.memberEnergy;
    const balance=energy-previousEnergy+loss+drag-work;previousEnergy=energy;
    if(!Number.isFinite(maxU+residual+kinetic+stat.peak+balance))throw Error('nonfinite shell');
    return {...stat,maxU,kinetic,residual,work,drag,loss,balance};
  }
  function advance(){begin();return finish();}
  return {members,memberMass,memberStress,normalForce,moment1,moment2,
    segments:bars.map(({i,j})=>[i,j]),jointNodes:joints.map(({left})=>bars[left].j),
    nodes,faces,dt,u,v,load,M,vm,advance,begin,port,finish,factorCopy,resolveBatch,area,band,hinges:hinges.length,
    inspect(q){const stats=measure(q);measure(u);return stats;}};
}

// Map a unit contact to a finite patch. Among all distributions with the
// prescribed resultant and moment choose the minimum weighted correction.
// Use the returned coefficients for both force and velocity/displacement.
export function patch(nodes,weights,point,direction){
  if([point,direction].some(p=>p.length!==3||!p.every(Number.isFinite)))throw RangeError('patch data');
  let sum=0;
  const centre=[0,0,0],map=new Map();
  for(const [i,w] of weights){
    if(!Number.isInteger(i)||!nodes[i]||!Number.isFinite(w)||w<0)throw RangeError('patch weight');
    if(!w)continue;
    sum+=w;map.set(i,(map.get(i)??0)+w);
    for(let k=0;k<3;k++)centre[k]+=w*nodes[i][k];
  }
  if(!(sum>0))throw RangeError('empty patch');
  for(let k=0;k<3;k++)centre[k]/=sum;
  const parts=[],A=[[0,0,0],[0,0,0],[0,0,0]];
  for(const [i,w] of map){
    const r=sub(nodes[i],centre),rr=dot(r,r);
    parts.push([i,w/sum,r]);
    for(let j=0;j<3;j++)for(let k=0;k<3;k++)A[j][k]+=w/sum*((j===k?rr:0)-r[j]*r[k]);
  }
  const moment=cross(sub(point,centre),direction);
  const det=dot(A[0],cross(A[1],A[2]));
  if(!(det>1e-12*(A[0][0]+A[1][1]+A[2][2])**3))throw RangeError('collinear patch');
  const b=A.map((_,k)=>dot(moment,cross(A[(k+1)%3],A[(k+2)%3]))/det);
  const H=[];
  for(const [i,w,r] of parts){
    const a=cross(b,r);
    for(let k=0;k<3;k++)H.push([3*i+k,w*(direction[k]+a[k])]);
  }
  return H;
}
