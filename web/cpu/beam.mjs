// TensorFEM beam-cpu/1. Euler-Bernoulli Hermite elements on bilateral
// Winkler support. Free ends, positive downward force. SI, Float64.
export const version='tensorfem.beam-cpu/1';
export function element(E,width,h,L,foundation){
  if(![E,width,h,L,foundation].every(x=>Number.isFinite(x)&&x>0))throw RangeError('invalid beam');
  const e=E*width*h**3/(12*L**3),f=foundation*width*L/420,q=L*L;
  const k=[12,6*L,-12,6*L,6*L,4*q,-6*L,2*q,-12,-6*L,12,-6*L,6*L,2*q,-6*L,4*q];
  const bed=[156,22*L,54,-13*L,22*L,4*q,13*L,-3*q,54,13*L,156,-22*L,-13*L,-3*q,-22*L,4*q];
  return k.map((v,i)=>v*e+bed[i]*f);
}
// Return the unit edge-load response. A linear contact can scale the
// answer by its actual force after resolving the series compliance.
export function floatingStrip({E,h,length,widths,foundation=989*9.80665}){
  if(!Array.isArray(widths)||widths.length<2||widths.length>512)throw RangeError('invalid mesh');
  const n=widths.length,N=2*n+2,l=length/n;
  // Write w = a0 + b0*x + v with v clamped at x=0. Eliminate v
  // first. The two rigid modes have no bending energy. Explicitly
  // isolating them avoids subtracting huge bending entries to recover
  // tiny buoyancy terms on short, stiff fragments.
  const a=new Float64Array(4*N),u=new Float64Array(N);
  const P=new Float64Array(N),Q=new Float64Array(N);
  let k0=0,k1=0,k2=0;
  for(let k=0;k<n;k++){
    const K=element(E,widths[k],h,l,foundation);
    const x=(k+.5)*l,f=foundation*widths[k]*l;
    k0+=f;k1+=f*x;k2+=f*(x*x+l*l/12);
    const R=[.5,l/12,.5,-l/12],S=[-l/10,-l*l/120,l/10,-l*l/120];
    for(let i=0;i<4;i++){
      P[2*k+i]+=f*R[i];Q[2*k+i]+=f*(x*R[i]+S[i]);
      for(let j=0;j<=i;j++)a[(2*k+i)*4+i-j]+=K[4*i+j];
    }
  }
  // SPD lower band, half bandwidth 3.
  for(let i=2;i<N;i++){
    const start=Math.max(i-3,2);
    for(let j=start;j<=i;j++){
      let t=a[4*i+i-j];
      for(let k=start;k<j;k++)t-=a[4*i+i-k]*a[4*j+j-k];
      if(i===j&&!(t>0))throw RangeError('singular floating strip');
      a[4*i+i-j]=i===j?Math.sqrt(t):t/a[4*j];
    }
  }
  function solve(rhs){
    const x=rhs.slice();
    x[0]=x[1]=0;
    for(let i=2;i<N;i++){
      for(let j=Math.max(2,i-3);j<i;j++)x[i]-=a[4*i+i-j]*x[j];
      x[i]/=a[4*i];
    }
    for(let i=N-1;i>=2;i--){
      for(let j=i+1;j<Math.min(i+4,N);j++)x[i]-=a[4*j+j-i]*x[j];
      x[i]/=a[4*i];
    }
    return x;
  }
  const m=solve(P),n1=solve(Q),v=new Float64Array(N);
  let c0=k0,c1=k1,c2=k2;
  for(let i=2;i<N;i++){c0-=P[i]*m[i];c1-=P[i]*n1[i];c2-=Q[i]*n1[i];}
  const det=c0*c2-c1*c1;
  if(!(det>0))throw RangeError('singular support');
  const a0=c2/det,b0=-c1/det;
  for(let i=0;i<N;i++){
    v[i]=-m[i]*a0-n1[i]*b0;
    u[i]=v[i]+(i%2?b0:a0+b0*(i/2)*l);
  }
  let stress=0,station=0,support=0;
  for(let i=0;i<n;i++){
    const k=2*i,w=v[k],t=v[k+1],z=v[k+2],r=v[k+3];
    support+=foundation*widths[i]*l*((u[k]+u[k+2])/2+l*(u[k+1]-u[k+3])/12);
    for(const end of [0,1]){
      const curvature=end?(6*(w-z)+l*(2*t+4*r))/l**2:(6*(z-w)-l*(4*t+2*r))/l**2;
      const s=Math.abs(curvature)*E*h/2;
      if(s>stress){stress=s;station=(i+end)*l;}
    }
  }
  const rigid=k2/(k0*k2-k1*k1);
  return {compliance:u[0],rigid,flexure:Math.max(0,u[0]-rigid),stress,station,support,u};
}
