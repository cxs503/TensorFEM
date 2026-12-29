// Free rectangular Mindlin plate on a Winkler bed. Q4 with assumed shear
// tied at edge midpoints (MITC4 on rectangles). SI, positive w downward.
// One symmetric unit line load at x=0. The caller superposes its response.
export const version='tensorfem.mitc4-winkler-cpu/1';
export function plate({h,E,foundation,nu=.3,length=24,halfWidth=4,n=12}){
  if(![h,E,foundation,nu,length,halfWidth].every(Number.isFinite)||
    !(h>0&&E>0&&foundation>0&&nu>-.99&&nu<.5&&length>=halfWidth&&halfWidth>0&&Number.isInteger(n)&&n>=2&&n<=48))
    throw RangeError('plate inputs');
  const dx=length/n,stride=n+1,N=3*stride*(2*n+1),bw=3*(stride+1)+3;
  const D=E*h**3/(12*(1-nu**2)),S=5/6*E*h/(2*(1+nu)),dA=dx*dx/4;
  const K=new Float64Array(bw*N),f=new Float64Array(N),bed=new Float64Array(N);
  const node=(i,j)=>3*(i+j*stride);
  const gauss=[-.5/Math.sqrt(3),.5/Math.sqrt(3)];
  const el=new Float64Array(144);
  // Local DOFs per node [w, slope_x, slope_y].
  for(const a of gauss)for(const b of gauss){
    const rows=[];
    for(const i of [0,1,2,3]){
      const sx=i%2?1:-1,sy=i>1?1:-1;
      const X=.5+sx*a,Y=.5+sy*b,u=sx*Y/dx,v=sy*X/dx;
      rows.push([X*Y,0,0,0,u,v],[0,u,0,v,-Y/2,0],[0,0,v,u,0,-X/2]);
    }
    rows.forEach(([w,x,y,t,r,s],i)=>rows.forEach(([W,X,Y,T,R,A],j)=>{
      el[i*12+j]+=dA*(foundation*w*W+D*(x*X+y*Y+nu*(x*Y+y*X)+(1-nu)/2*t*T)+S*(r*R+s*A));
    }));
  }
  for(let j=0;j<2*n;j++){
    // Integrate a normalized parabolic edge load over intersecting edges.
    const y=(j-n)*dx,lo=Math.max(-halfWidth,y),hi=Math.min(halfWidth,y+dx);
    if(hi>lo)for(const a of gauss){
      const q=(lo+hi)/2+a*(hi-lo),v=(q-y)/dx;
      const load=.75*(1-(q/halfWidth)**2)/halfWidth*(hi-lo)/2;
      f[node(0,j)]+=load*(1-v);f[node(0,j+1)]+=load*v;
    }
    for(let i=0;i<n;i++){
      const ids=[];
      for(const k of [node(i,j),node(i+1,j),node(i,j+1),node(i+1,j+1)]){
        bed[k]+=foundation*dA;ids.push(k,k+1,k+2);
      }
      for(let r=0;r<12;r++)for(let c=0;c<=r;c++)
        K[ids[r]*bw+ids[r]-ids[c]]+=el[r*12+c];
    }
  }
  // In-place banded LL^T.
  const u=f.slice();
  for(let i=0;i<N;i++){
    const low=Math.max(0,i-bw+1);
    for(let j=low;j<=i;j++){
      let q=K[i*bw+i-j];
      for(let k=low;k<j;k++)q-=K[i*bw+i-k]*K[j*bw+j-k];
      if(i===j&&!(q>0))throw Error('plate stiffness');
      K[i*bw+i-j]=i===j?Math.sqrt(q):q/K[j*bw];
    }
    for(let j=low;j<i;j++)u[i]-=K[i*bw+i-j]*u[j];
    u[i]/=K[i*bw];
  }
  let support=0,compliance=0,mx=0,my=0;
  for(let i=N-1;i>=0;i--){
    for(let j=i+1;j<Math.min(N,i+bw);j++)u[i]-=K[j*bw+j-i]*u[j];
    u[i]/=K[i*bw];
    support+=bed[i]*u[i];compliance+=f[i]*u[i];
    // Use the centroid of each boundary hat, not a lumped nodal arm.
    const col=i/3%stride,row=Math.floor(i/3/stride);
    mx+=bed[i]*u[i]*dx*(col+(col===0?1/3:col===n?-1/3:0));
    my+=bed[i]*u[i]*dx*(row-n+(row===0?1/3:row===2*n?-1/3:0));
  }
  // Patch average of centre moments at nodes, converted to extreme fibre
  // stresses. Tensor components rotate with the load frame, not the mesh.
  const field=new Float64Array(N),count=new Uint8Array(N);
  for(let j=0;j<2*n;j++)for(let i=0;i<n;i++){
    const a=node(i,j),b=node(i+1,j),c=node(i,j+1),d=node(i+1,j+1);
    const X=k=>(u[b+k]-u[a+k]+u[d+k]-u[c+k])/(2*dx);
    const Y=k=>(u[c+k]-u[a+k]+u[d+k]-u[b+k])/(2*dx);
    const C=6*D/(h*h);
    for(const k of [a,b,c,d]){
      field[k]+=C*(X(1)+nu*Y(2));field[k+1]+=C*(Y(2)+nu*X(1));
      field[k+2]+=C*(1-nu)/2*(Y(1)+X(2));count[k]++;
    }
  }
  let peak=0;
  for(let k=0;k<N;k+=3){
    for(let l=0;l<3;l++)field[k+l]/=count[k];
    peak=Math.max(peak,Math.abs(field[k]+field[k+1])/2+Math.hypot((field[k]-field[k+1])/2,field[k+2]));
  }
  function sample(x,y){
    if(!(x>=0&&x<=length&&Math.abs(y)<=length))return null;
    const a=x/dx,b=y/dx+n,i=Math.min(n-1,Math.floor(a)),j=Math.min(2*n-1,Math.floor(b));
    const m=a-i,p=b-j,k=node(i,j);
    const interp=(A,r)=>((1-m)*A[k+r]+m*A[k+r+3])*(1-p)+
      ((1-m)*A[k+r+3*stride]+m*A[k+r+3*stride+3])*p;
    return {w:interp(u,0),xx:interp(field,0),yy:interp(field,1),xy:interp(field,2)};
  }
  return {n,dx,support,mx,my,compliance,peak,sample,dofs:N};
}
