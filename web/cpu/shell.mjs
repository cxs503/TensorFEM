// TensorFEM free, orientable triangulated shell, SI, infinitesimal motion.
// CST plane stress and discrete Kirchhoff bending by change in dihedral.
// Three translational DOFs per vertex. Dynamic inertia relief on all six
// mass-orthogonal rigid modes; no artificial clamps or diagonal springs.
export const version='tensorfem.tri-shell-cpu/1';
const sub=(a,b)=>a.map((v,k)=>v-b[k]);
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a];
const norm=a=>Math.sqrt(dot(a,a));
const unit=a=>a.map(x=>x/norm(a));
export function shell({nodes,faces,dt,mass,E,nu=.3,t,bending=1,damping=0}){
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
  for(let i=0;i<N;i++)M[i]*=mass/area;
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
  function measure(q){
    Ku.fill(0);
    let peak=0,face=0,membrane=0,flexural=0,edgeMoment=0;
    for(let i=0;i<N;i++){
      Ku[i]+=K[i*W]*q[i];
      for(let j=Math.max(0,i-band);j<i;j++){
        const a=K[entry(i,j)];Ku[i]+=a*q[j];Ku[j]+=a*q[i];
      }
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
    return {peak,face,membrane,flexural,edgeMoment};
  }
  function advance(){
    f.set(load);load.fill(0);
    for(const b of basis){
      let a=0;for(let i=0;i<N;i++)a+=b[i]*f[i];
      for(let i=0;i<N;i++)f[i]-=a*M[i]*b[i];
    }
    for(let i=0;i<N;i++){
      let a=dt*(f[i]-Ku[i])+M[i]*v[i];
      for(let j=Math.max(0,i-band);j<i;j++)a-=R[entry(i,j)]*rhs[j];
      rhs[i]=a/R[i*W];
    }
    let maxU=0,kinetic=0;
    for(let i=N-1;i>=0;i--){
      let a=rhs[i];
      for(let j=i+1;j<=Math.min(N-1,i+band);j++)a-=R[entry(j,i)]*rhs[j];
      rhs[i]=a/R[i*W];u[i]+=dt*rhs[i];
      kinetic+=.5*M[i]*rhs[i]**2;
      if(i%3===0)maxU=Math.max(maxU,Math.hypot(u[i],u[i+1],u[i+2]));
    }
    const stat=measure(u);
    let residual=0;
    for(let i=0;i<N;i++){
      residual=Math.max(residual,Math.abs(f[i]-Ku[i]-M[i]*((rhs[i]-v[i])/dt+damping*rhs[i])));
      v[i]=rhs[i];
    }
    if(!Number.isFinite(maxU+residual+kinetic+stat.peak))throw Error('nonfinite shell');
    return {...stat,maxU,kinetic,residual};
  }
  return {nodes,faces,dt,u,v,load,M,vm,advance,area,band,hinges:hinges.length,
    inspect(q){const stats=measure(q);measure(u);return stats;}};
}
