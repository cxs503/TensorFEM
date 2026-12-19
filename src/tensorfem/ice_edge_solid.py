"""One-way 3-D linear elastic check on a plate's nominal first-failure state.

Half-domain with symmetry y=0, z down from the loaded face. The far x and y
cuts take plate rotations, transverse displacement and zero membrane motion.
The same pressure quadrature transfers full tractions and their moments.
"""
from math import sqrt
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from .solid3d import structured_hex_mesh, elasticity_matrix_3d, hex8_stiffness, _b, _hex_gradient


def solid_patch(ind, state, n=6, span=3):
    if n not in (3,4,6,8,10,12) or span not in (2,3,4):
        raise ValueError("unsupported refinement")
    p,mat = ind.p,ind.p.sheet
    if getattr(ind,'last_state',None) is not state:
        raise ValueError("evaluate the requested contact state immediately before transfer")
    h=mat.h
    L=span*h
    m=n*span
    pts,cells=structured_hex_mesh(L,L,h,m,m,n)
    xyz,conn=pts.numpy(),cells.numpy()
    dxyz=(3*conn[:,:,None]+np.arange(3)).reshape(-1,24)
    xy=pts[cells[:1]]
    material=elasticity_matrix_3d(torch.tensor([mat.E],dtype=pts.dtype),torch.tensor([mat.nu],dtype=pts.dtype))
    ke,_=hex8_stiffness(xy,material)
    ndof=3*len(pts)
    rows=np.repeat(dxyz,24,axis=1).ravel()
    cols=np.tile(dxyz,(1,24)).ravel()
    K=coo_matrix((np.tile(ke.numpy().ravel(),len(conn)),(rows,cols)),shape=(ndof,ndof)).tocsc()
    # Consistent hydrostatic stiffness on the bottom faces only.
    base=3*conn[-m*m:,4:]+2
    block=mat.k*(h/n)**2*np.array([[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]])/36
    K+=coo_matrix((np.tile(block.ravel(),len(base)),
                  (np.repeat(base,4,axis=1).ravel(),np.tile(base,(1,4)).ravel())),shape=K.shape).tocsc()
    # Bilinear face transfer preserves constant and linear fields (virtual work).
    active=ind.projected_pressure>0
    x,y=ind.x[active],ind.y[active]
    if len(x)==0 or max(x.max(),y.max())>=L:
        raise ValueError("loaded footprint outside patch or empty")
    point=np.column_stack((x,y,np.zeros_like(x)))
    force=np.outer((ind.area*ind.projected_pressure)[active],[ind.ratio,ind.tangent_y,1.])
    X,Y=x*n/h,y*n/h
    i,j=X.astype(int),Y.astype(int)
    a,b=X-i,Y-j
    faces=conn[j*m+i,:4]
    weights=np.stack([(1-a)*(1-b),a*(1-b),a*b,(1-a)*b],axis=1)
    rhs=np.zeros_like(xyz)
    np.add.at(rhs,faces,weights[:,:,None]*force[:,None,:])
    total=force.sum(0)
    transfer=np.linalg.norm(rhs.sum(0)-total)/np.linalg.norm(total)
    moment=np.linalg.norm(np.cross(point,force).sum(0)-np.cross(xyz,rhs).sum(0))/(h*np.linalg.norm(total))
    X,Y,Z=xyz.T
    far=np.isclose(X,L)|np.isclose(Y,L)
    prescribed=RegularGridInterpolator((p.xy,p.xy),state.reshape(len(p.xy),len(p.xy),3))(xyz[far,:2])
    disp=np.zeros_like(xyz)
    disp[far,:2]=prescribed[:,1:]*(Z[far,None]-h*.5)
    disp[far,2]=prescribed[:,0]
    free=np.repeat((~far)[:,None],3,axis=1)
    free[np.isclose(Y,0),1]=False
    mask=free.ravel()
    d=disp.ravel()
    factor=splu(K[mask,:][:,mask],permc_spec="MMD_AT_PLUS_A")
    d[mask]=factor.solve((rhs.ravel()-K@d)[mask])
    residual=(K@d-rhs.ravel())
    residual_norm=np.linalg.norm(residual[mask])/np.linalg.norm(total)
    support=residual.copy()
    support[mask]=0
    buoy=np.array([0.,0.,mat.k*(h/n)**2*d[base].sum()/4])
    balance=np.linalg.norm(support.reshape(-1,3).sum(0)+total-buoy)/np.linalg.norm(total)
    # Recover principal stresses at all eight integration points, no nodal averaging.
    top=bottom=peak=-np.inf
    least=np.inf
    centres=xyz[conn].mean(1)
    peaks=np.full(len(conn),-np.inf)
    for param in np.ndindex(2,2,2):
        gp=(np.array(param)*2-1)/sqrt(3)
        B=_b(_hex_gradient(xy,*gp)[0])
        sigma=d[dxyz]@(material@B)[0].numpy().T
        S=sigma[:,[0,3,5,3,1,4,5,4,2]].reshape(-1,3,3)
        eig=np.linalg.eigvalsh(S)
        top=max(top,float(eig[:m*m,2].max()))
        bottom=max(bottom,float(eig[-m*m:,2].max()))
        k=eig[:,2].argmax()
        peaks=np.maximum(peaks,eig[:,2])
        if eig[k,2]>peak:
            peak=eig[k,2]
            position=centres[k]+gp*h/(2*n)
        least=min(least,float(eig[:,0].min()))
    if not np.isfinite(peaks).all() or max(transfer,moment,balance,residual_norm)>1e-7:
        raise ArithmeticError("submodel equilibrium or finite state failed")
    report=dict(layers=n,span_h=span,dx_m=h/n,dofs=ndof,elements=len(conn),
                force_error=transfer,moment_error=moment,balance=balance,free_residual=residual_norm,
                peak_tensile_Pa=peak,top_layer_max_Pa=top,bottom_layer_max_Pa=bottom,
                min_principal_Pa=least,location_m=position.tolist(),
                w_origin_m=disp[0,2],load_half_N=total.tolist(),
                volume_above_flexural_m3=float((peaks>mat.flexural).sum()*(h/n)**3))
    return report,xyz,conn,disp,peaks
