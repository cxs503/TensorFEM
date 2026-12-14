"""Independent unit-square Mindlin Ritz model using separable integration."""
import numpy as np
from numpy.polynomial.legendre import leggauss

def rigidities(angles,h):
    q=np.linalg.inv([[1/25e9,-.25/25e9,0],[-.25/25e9,1/1e9,0],[0,0,1/.5e9]])
    bending=np.zeros((3,3))
    shear=np.zeros((2,2))
    for i,angle in enumerate(angles):
        c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        t=np.array([[c*c,s*s,c*s],[s*s,c*c,-c*s],[-2*c*s,2*c*s,c*c-s*s]])
        r=np.array([[c,s],[-s,c]])
        z=(i/len(angles)-.5)*h
        dz=h/len(angles)
        bending+=t.T@q@t*((z+dz)**3-z**3)/3
        shear+=(5/6)*dz*r.T@np.diag([.5e9,.2e9])@r
    return bending,shear

def reference(angles,h,n):
    # w uses sin/sin, rotations cos/sin and sin/cos, including the
    # admissible zero-frequency cosine functions in each rotation.
    bases=[(i,j,k) for k in range(3) for i in range(int(k!=1),n+1)
           for j in range(int(k!=2),n+1)]
    i,j,k=np.array(bases).T
    x,weights=leggauss(2*n+12)
    arg=np.outer(np.arange(n+1)*np.pi,(x+1)/2)
    table=np.vstack([np.sin(arg),np.cos(arg)])
    overlaps=(table*(weights/2))@table.T
    bx=i+(k==1)*(n+1)
    by=j+(k==2)*(n+1)
    def term(family,dx=0,dy=0):
        ix=(bx+n+1)%(2*(n+1)) if dx else bx
        iy=(by+n+1)%(2*(n+1)) if dy else by
        factor=(k==family).astype(float)
        if dx: factor*=np.where(k==1,-1.,1.)*np.pi*i
        if dy: factor*=np.where(k==2,-1.,1.)*np.pi*j
        return ix,iy,factor
    bend=[[term(1,dx=1)],[term(2,dy=1)],[term(1,dy=1),term(2,dx=1)]]
    shear=[[term(0,dx=1),term(1)],[term(0,dy=1),term(2)]]
    matrix=np.zeros((len(k),len(k)))
    for terms,stiff in zip([bend,shear],rigidities(angles,h)):
        for a,ta in enumerate(terms):
            for b,tb in enumerate(terms):
                for ax,ay,af in ta:
                    for bx1,by1,bf in tb:
                        matrix+=stiff[a,b]*np.outer(af,bf)*overlaps[np.ix_(ax,bx1)]*overlaps[np.ix_(ay,by1)]
    force=((k==0)&(i==1)&(j==1))*.25
    u=np.linalg.solve(matrix,force)
    return float(np.sum(u*(k==0)*np.sin(np.pi*i/2)*np.sin(np.pi*j/2)))

