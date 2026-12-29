// Uniform free-free Euler-Bernoulli beam, SI. Relative motion about the
// accelerating mass frame. DOFs [transverse displacement, slope] at nodes.
export const version='tensorfem.free-beam-cpu/1';
export function girder({length,mass,EI,dt,n=30,damping=.035}){
  if(![length,mass,EI,dt,damping].every(Number.isFinite)||Math.min(length,mass,EI,dt)<=0||
    damping<0||!Number.isInteger(n)||n<2||n>512)throw RangeError('beam parameters');
  const h=length/n,h2=h*h,N=2*n+2,vec=()=>new Float64Array(N);
  const M=new Float64Array(N*7),K=M.slice(),L=M.slice();
  const m=[156,22*h,54,-13*h,22*h,4*h2,13*h,-3*h2,54,13*h,156,-22*h,-13*h,-3*h2,-22*h,4*h2];
  const k=[12,6*h,-12,6*h,6*h,4*h2,-6*h,2*h2,-12,-6*h,12,-6*h,6*h,2*h2,-6*h,4*h2];
  const at=(i,j)=>7*i+3+j-i;
  for(let e=0;e<n;e++)for(let i=0;i<4;i++)for(let j=0;j<4;j++){
    const p=at(2*e+i,2*e+j);
    M[p]+=mass/(420*n)*m[4*i+j];K[p]+=EI/(h*h2)*k[4*i+j];
  }
  // Rayleigh damping at the first and third continuum bending frequencies.
  const scale=Math.sqrt(EI/(mass*length**3)),w1=4.730040745**2*scale,w3=10.99560784**2*scale;
  const b=2*damping/(w1+w3),a=b*w1*w3;
  const inertia=mass*length**2/12,translation=vec(),rotation=vec();
  const lo=i=>Math.max(0,i-3),hi=i=>Math.min(N-1,i+3);
  for(let i=0;i<N;i++){
    for(let j=lo(i);j<=hi(i);j++){
      const v=M[at(i,j)];
      if(j%2===0)translation[i]+=v;
      rotation[i]+=v*(j%2?1:j*h/2-length/2);
    }
    for(let j=lo(i);j<=i;j++){
      const p=at(i,j);
      let x=M[p]*(1+a*dt/2)+K[p]*(dt*dt/4+b*dt/2);
      for(let r=lo(i);r<j;r++)x-=L[at(i,r)]*L[at(j,r)];
      if(i===j&&!(x>0))throw Error('beam factorization');
      L[p]=i===j?Math.sqrt(x):x/L[at(j,j)];
    }
  }
  const u=vec(),v=vec(),acc=vec(),F=vec(),curvature=new Float64Array(n);
  let force=0,moment=0;
  function load(x,f,couple=0){
    if(![x,f,couple].every(Number.isFinite)||x<0||x>length)throw RangeError('point load');
    const e=Math.min(n-1,Math.floor(x/h)),i=2*e,t=x/h-e,r=1-t;
    F[i]+=f*r*r*(1+2*t)-couple*6*t*r/h;
    F[i+1]+=f*h*t*r*r+couple*r*(1-3*t);
    F[i+2]+=f*t*t*(3-2*t)+couple*6*t*r/h;
    F[i+3]-=f*h*t*t*r+couple*t*(2-3*t);
    force+=f;moment+=f*(x-length/2)+couple;
  }
  function advance(){
    for(let i=0;i<N;i++){
      u[i]+=dt*v[i]+dt*dt/4*acc[i];v[i]+=dt/2*acc[i];
    }
    for(let i=0;i<N;i++){
      let x=F[i]-translation[i]*force/mass-rotation[i]*moment/inertia;
      for(let j=lo(i);j<=hi(i);j++){
        const p=at(i,j);
        x-=K[p]*(u[j]+b*v[j])+M[p]*a*v[j];
      }
      for(let j=lo(i);j<i;j++)x-=L[at(i,j)]*acc[j];
      acc[i]=x/L[at(i,i)];
    }
    for(let i=N-1;i>=0;i--){
      let x=acc[i];
      for(let j=i+1;j<=hi(i);j++)x-=L[at(j,i)]*acc[j];
      acc[i]=x/L[at(i,i)];
      u[i]+=dt*dt/4*acc[i];v[i]+=dt/2*acc[i];
    }
    let energy=0,residual=0;
    for(let i=0;i<N;i++){
      let err=F[i]-translation[i]*force/mass-rotation[i]*moment/inertia;
      for(let j=lo(i);j<=hi(i);j++){
        const p=at(i,j);
        err-=M[p]*(acc[j]+a*v[j])+K[p]*(u[j]+b*v[j]);
        energy+=.5*(u[i]*K[p]*u[j]+v[i]*M[p]*v[j]);
      }
      residual=Math.max(residual,Math.abs(err)/(i%2?h:1));
    }
    if(!Number.isFinite(energy+residual))throw Error('beam divergence');
    for(let e=0;e<n;e++)curvature[e]=(u[2*e+3]-u[2*e+1])/h;
    const stat={force,moment,energy,residual};
    force=moment=0;F.fill(0);return stat;
  }
  return {u,v,curvature,h,load,advance};
}
