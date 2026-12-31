// Free rectangular Mindlin plate on a Winkler bed. Q4 with assumed shear
// tied at edge midpoints (MITC4 on rectangles). SI, positive w downward.
// One symmetric unit line load at x=0. The caller superposes its response.
export const version='tensorfem.mitc4-winkler-cpu/2';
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
  const stiffness=K.slice(),u=f.slice();
  factor(K);solve(K,u);
  function factor(K){
    for(let i=0;i<N;i++){
      const low=Math.max(0,i-bw+1);
      for(let j=low;j<=i;j++){
        let q=K[i*bw+i-j];
        for(let k=low;k<j;k++)q-=K[i*bw+i-k]*K[j*bw+j-k];
        if(i===j&&!(q>0))throw Error('plate stiffness');
        K[i*bw+i-j]=i===j?Math.sqrt(q):q/K[j*bw];
      }
    }
  }
  function solve(K,u){
    for(let i=0;i<N;i++){
      const low=Math.max(0,i-bw+1);
      for(let j=low;j<i;j++)u[i]-=K[i*bw+i-j]*u[j];
      u[i]/=K[i*bw];
    }
    for(let i=N-1;i>=0;i--){
      for(let j=i+1;j<Math.min(N,i+bw);j++)u[i]-=K[j*bw+j-i]*u[j];
      u[i]/=K[i*bw];
    }
  }
  let support=0,compliance=0,mx=0,my=0;
  for(let i=N-1;i>=0;i--){
    support+=bed[i]*u[i];compliance+=f[i]*u[i];
    // Use the centroid of each boundary hat, not a lumped nodal arm.
    const col=i/3%stride,row=Math.floor(i/3/stride);
    mx+=bed[i]*u[i]*dx*(col+(col===0?1/3:col===n?-1/3:0));
    my+=bed[i]*u[i]*dx*(row-n+(row===0?1/3:row===2*n?-1/3:0));
  }
  // Patch average of centre moments at nodes, converted to extreme fibre
  // stresses. Tensor components rotate with the load frame, not the mesh.
  function recovery(u,v){
    const field=new Float64Array(N),count=new Uint8Array(N);
    for(let j=0;j<=2*n;j++)for(let i=0;i<=n;i++)
      count[node(i,j)]=(i>0&&i<n?2:1)*(j>0&&j<2*n?2:1);
    function recover(){
      field.fill(0);
      for(let j=0;j<2*n;j++)for(let i=0;i<n;i++){
        const a=node(i,j),b=node(i+1,j),c=node(i,j+1),d=node(i+1,j+1);
        const X=k=>(u[b+k]-u[a+k]+u[d+k]-u[c+k])/(2*dx);
        const Y=k=>(u[c+k]-u[a+k]+u[d+k]-u[b+k])/(2*dx);
        const C=6*D/(h*h);
        for(const k of [a,b,c,d]){
          field[k]+=C*(X(1)+nu*Y(2));field[k+1]+=C*(Y(2)+nu*X(1));
          field[k+2]+=C*(1-nu)/2*(Y(1)+X(2));
        }
      }
      let peak=0;
      for(let k=0;k<N;k+=3){
        for(let l=0;l<3;l++)field[k+l]/=count[k];
        peak=Math.max(peak,Math.abs(field[k]+field[k+1])/2+Math.hypot((field[k]-field[k+1])/2,field[k+2]));
      }
      return peak;
    }
    function sample(x,y){
      if(!(x>=0&&x<=length&&Math.abs(y)<=length))return null;
      const a=x/dx,b=y/dx+n,i=Math.min(n-1,Math.floor(a)),j=Math.min(2*n-1,Math.floor(b));
      const m=a-i,p=b-j,k=node(i,j);
      const interp=(A,r)=>((1-m)*A[k+r]+m*A[k+r+3])*(1-p)+
        ((1-m)*A[k+r+3*stride]+m*A[k+r+3*stride+3])*p;
      return {w:interp(u,0),...(v?{speed:interp(v,0)}:{}),xx:interp(field,0),yy:interp(field,1),xy:interp(field,2)};
    }
    return {sample,recover};
  }
  const {sample,recover}=recovery(u),peak=recover();
  return {n,dx,support,mx,my,compliance,peak,sample,dofs:N,dynamic};

  // Backward Euler, lumped translational and rotary inertia, C=alpha M.
  // Each independent edge patch shares the effective tangent and unit
  // response. predict() and finish() bracket the contact iterations.
  function dynamic({density,dt,alpha=0}){
    if(![density,dt,alpha].every(Number.isFinite)||density<=0||dt<=0||alpha<0)
      throw RangeError('plate dynamics');
    const mass=new Float64Array(N),A=stiffness.map(k=>dt*dt*k),r=1+alpha*dt;
    for(let i=0;i<N;i+=3){
      mass[i]=density*h*bed[i]/foundation;
      mass[i+1]=mass[i+2]=mass[i]*h*h/12;
    }
    for(let i=0;i<N;i++)A[i*bw]+=r*mass[i];
    factor(A);
    const unit=f.map(q=>dt*q);
    solve(A,unit);
    let effective=0;
    for(let i=0;i<N;i+=3)effective+=f[i]*unit[i]/dt;
    function patch(){
      const u=new Float64Array(N),v=new Float64Array(N),free=new Float64Array(N);
      const {sample,recover}=recovery(u,v);
      let pending=false;
      const state={predict,finish,advance,sample,mean:0,w:0,speed:0,peak:0,kinetic:0,strain:0,work:0,dissipation:0};
      function predict(){
        if(pending)throw Error('unfinished plate step');
        for(let i=0;i<N;i++)free[i]=mass[i]*(r*u[i]+dt*v[i]);
        solve(A,free);
        let speed=0;
        for(let i=0;i<N;i+=3)speed+=f[i]*(free[i]-u[i])/dt;
        pending=true;
        return speed;
      }
      function finish(impulse){
        if(!pending||!Number.isFinite(impulse))throw RangeError('plate impulse');
        let w=0,mean=0,speed=0,kinetic=0,strain=0;
        for(let i=0;i<N;i++){
          const x=free[i]+impulse*unit[i],y=(x-u[i])/dt;
          u[i]=x;v[i]=y;
          if(i%3===0)mean+=mass[i]*x;
          kinetic+=.5*mass[i]*y*y;
          w+=f[i]*x;speed+=f[i]*y;
        }
        // Independent banded quadratic form, including both off-diagonals.
        for(let i=0;i<N;i++){
          let row=.5*stiffness[i*bw]*u[i];
          for(let j=1;j<=Math.min(i,bw-1);j++)row+=stiffness[i*bw+j]*u[i-j];
          strain+=row*u[i];
        }
        pending=false;
        Object.assign(state,{mean:mean/(2*length*length*density*h),w,speed,kinetic,strain,peak:recover()});
        state.work+=impulse*speed;
        state.dissipation+=2*alpha*dt*kinetic;
        return state;
      }
      function advance(force){
        if(!Number.isFinite(force))throw RangeError('plate force');
        predict();return finish(force*dt);
      }
      return state;
    }
    return {patch,dt,density,alpha,effective};
  }
}
