"""Quasistatic, symmetric wedge indentation of a floating plate up to first failure.

SI throughout. Q4 Mindlin with MITC shear, consistent hydrostatic foundation,
transverse plate equilibrium under a direction-corrected projected
contact pressure. No post-failure or steady ship resistance prediction.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import sin, tan, radians, sqrt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
import torch
from .plate import q4_mindlin_stiffness


@dataclass(frozen=True)
class Sheet:
    E: float
    h: float
    flexural: float
    crushing: float
    nu: float = .3
    k: float = 989.*9.80665

    def __post_init__(self):
        v = np.asarray([self.E, self.h, self.flexural, self.crushing, self.k])
        if not (np.all(np.isfinite(v)) and np.all(v > 0) and -1 < self.nu < .5):
            raise ValueError("positive finite sheet properties required")

    @property
    def rigidity(self):
        return self.E*self.h**3/(12*(1-self.nu**2))


def grid(step, end):
    # Nested central patch. Double side lengths only in the outer domain.
    if step not in (.5, .25, .125, .0625, .03125) or end not in (48, 72, 96, 144):
        raise ValueError("unsupported grid")
    x = [0.]
    while x[-1] < end:
        d = min(2., step * 2**max(0, int(np.log2(max(1., x[-1])))))
        x.append(x[-1]+d)
    return np.array(x)


@lru_cache(maxsize=512)
def _element(a, b, sheet):
    xy = torch.tensor([[0.,0.], [a,0.], [a,b], [0.,b]], dtype=torch.float64)
    K = q4_mindlin_stiffness(xy, sheet.E, sheet.nu, sheet.h, shear_treatment="mitc").numpy()
    K[::3,::3] += sheet.k*a*b/36*np.array([[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]])
    return K


class Plate:
    """x >= 0 ahead, y >= 0 from symmetry plane. Free edges except symmetry."""
    def __init__(self, sheet, step=.125, extent=96, quarter=False):
        self.sheet, self.quarter = sheet, quarter
        self.xy = grid(step, extent)
        n = len(self.xy)
        i,j = np.indices((n-1,n-1)).reshape(2,-1)
        nodes = (n*i+j)[:,None] + np.array([0,n,n+1,1])
        dofs = (3*nodes[:,:,None]+np.arange(3)).reshape(-1,12)
        a,b = np.diff(self.xy)[i], np.diff(self.xy)[j]
        local = np.array([_element(x,y,sheet) for x,y in zip(a,b)])
        K = coo_matrix((local.ravel(), (np.repeat(dofs,12,axis=1).ravel(),
                          np.tile(dofs,(1,12)).ravel())), shape=(3*n*n,3*n*n)).tocsc()
        mask = np.ones(3*n*n, bool)
        mask[2::3*n] = False  # theta_y on centreline
        if quarter:
            mask[1:3*n:3] = False
        self.K, self.mask = K, mask
        self.factor = splu(K[mask,:][:,mask], permc_spec="MMD_AT_PLUS_A")
        self.areas = np.bincount(nodes.ravel(), np.repeat(a*b/4,4))
        self.nodes, self.a, self.b = nodes,a,b
        self.cx = self.xy[i]+a/2
        self.cy = self.xy[j]+b/2

    def solve(self, rhs):
        u = np.zeros_like(rhs, dtype=float)
        u[self.mask] = self.factor.solve(rhs[self.mask])
        return u

    def principal(self, u):
        """Maximum magnitude of the two face principal bending stresses at cell centres."""
        tx,ty = u[1::3][self.nodes], u[2::3][self.nodes]
        x = np.array([-1.,1.,1.,-1.])
        y = np.array([-1.,-1.,1.,1.])
        xx,yy = tx@x/(2*self.a),ty@y/(2*self.b)
        xy = (tx@y/(2*self.b)+ty@x/(2*self.a))/2
        nu = self.sheet.nu
        mean = (1+nu)*(xx+yy)/2
        dev = (1-nu)*np.hypot((xx-yy)/2,xy)
        return (abs(mean)+dev)*self.sheet.rigidity*6/self.sheet.h**2

    def circle(self, radius, load):
        """Quadrant circular patch. Normalise the total force after quadrature."""
        if not self.quarter or not 0 < radius < self.xy[-1]:
            raise ValueError("quarter plate required")
        weights = np.zeros(len(self.areas))
        p,w = np.polynomial.legendre.leggauss(8)
        for i,s in enumerate(p):
            for j,t in enumerate(p):
                x = self.cx+s*self.a/2
                y = self.cy+t*self.b/2
                N = .25*np.array([(1-s)*(1-t),(1+s)*(1-t),(1+s)*(1+t),(1-s)*(1+t)])
                dA = self.a*self.b*.25*w[i]*w[j]*(x*x+y*y<=radius**2)
                weights += np.bincount(self.nodes.ravel(), (dA[:,None]*N).ravel(),minlength=len(weights))
        if weights.sum() == 0:
            raise ValueError("patch below integration resolution")
        rhs = np.zeros(len(self.mask))
        rhs[::3] = weights*load/(4*weights.sum())
        return self.solve(rhs)


class Indentation:
    """Condense the full plate onto a local, unilateral normal contact footprint."""
    def __init__(self, plate, stem_deg=30., entry_deg=21., friction=.04, penalty=1.):
        if plate.quarter or not (0<stem_deg<80 and 0<entry_deg<60 and
                                 0<=friction<1 and 0<penalty<=100):
            raise ValueError("unsupported wedge or symmetry")
        self.p = p = plate
        self.sx = tan(radians(stem_deg))
        self.sy = self.sx/sin(radians(entry_deg))
        nz = 1/sqrt(1+self.sx**2+self.sy**2)
        nx = nz*self.sx
        tangent = sqrt(1-nx*nx)
        # Coulomb traction in the projected ship advance direction.
        down = 1-friction*nx/tangent
        self.ratio = (nx+friction*tangent)/(nz*down)
        self.cap = p.sheet.crushing*down
        self.stiffness = penalty*p.sheet.E/p.sheet.h*nz*down
        # 2 x 2 pressure quadrature on a fixed contact search region.
        self.limit = 1.5
        active = (p.cx-p.a/2+(p.cy-p.b/2)*self.sy/self.sx < self.limit+.51)
        pts, ix = np.unique(p.nodes[active].ravel(),return_inverse=True)
        self.indices = 3*pts
        rows,cols,vals,offsets,weights = [],[],[],[],[]
        for s in (-1/sqrt(3),1/sqrt(3)):
            for t in (-1/sqrt(3),1/sqrt(3)):
                N = .25*np.array([(1-s)*(1-t),(1+s)*(1-t),(1+s)*(1+t),(1-s)*(1+t)])
                m = active.sum()
                rows.extend(np.repeat(len(offsets)+np.arange(m),4))
                cols.extend(ix.ravel())
                vals.extend(np.tile(N,m))
                x = p.cx[active]+s*p.a[active]/2
                y = p.cy[active]+t*p.b[active]/2
                offsets.extend(x*self.sx+y*self.sy)
                weights.extend(p.a[active]*p.b[active]/4)
        self.N = coo_matrix((vals,(rows,cols)),shape=(len(weights),len(pts))).tocsr()
        # Contact coordinates retained for conservative transfer to a 3D submodel.
        n = len(p.xy)
        self.x,self.y = self.N@p.xy[pts//n], self.N@p.xy[pts%n]
        self.tangent_y = self.sy
        self.area,self.offsets = np.array(weights),np.array(offsets)
        # Retain only the contact-to-contact compliance and solve in blocks.
        # A dense (all DOFs x contact DOFs) array exhausts small CPU nodes.
        C = np.empty((len(pts),len(pts)))
        for start in range(0,len(pts),16):
            idx = self.indices[start:start+16]
            rhs = np.zeros((len(p.mask),len(idx)))
            rhs[idx,np.arange(len(idx))] = 1
            C[:,start:start+len(idx)] = p.solve(rhs)[self.indices]
        self.S = np.linalg.inv((C+C.T)*.5)
        self.S = (self.S+self.S.T)*.5
        self.cache = {0.:np.zeros(len(pts))}

    def evaluate(self, advance):
        if not (0 <= advance <= self.limit):
            raise ValueError("outside search area")
        goal = self.sx*advance-self.offsets
        k,cap,N = self.stiffness,self.cap,self.N
        def state(d):
            gap = goal-N@d
            pressure = np.clip(gap*k,0,cap)
            energy = .5*d@(self.S@d) + self.area@(pressure*(gap-.5*pressure/k))
            force = N.T@(self.area*pressure)
            return energy, gap, pressure, force, self.S@d-force
        d = self.cache[min(self.cache,key=lambda a: abs(a-advance))].copy()
        for it in range(90):
            merit, gap, pressure, force, res = state(d)
            rel = np.linalg.norm(res,np.inf)/max(1.,force.sum())
            if rel < 2e-7:
                break
            grad = self.area*k*((gap>0)&(gap*k<cap))
            H = self.S + (N.T@N.multiply(grad[:,None])).toarray()
            delta = np.linalg.solve(H,res)
            scale = 1.
            while scale>1e-10 and state(d-scale*delta)[0]>merit-.0001*scale*(res@delta)+1e-9:
                scale *= .5
            d -= scale*delta
        else:
            raise ArithmeticError(f"contact did not converge ({advance}, {rel})")
        self.cache[advance] = d
        self.projected_pressure = pressure.copy()
        rhs = np.zeros(len(self.p.mask))
        rhs[self.indices] = force
        u = self.p.solve(rhs)
        self.last_state = u
        p = self.p
        stress = p.principal(u)
        peak = int(stress.argmax())
        support = np.sum(p.areas*u[::3])*p.sheet.k
        balance = abs(support-force.sum())/max(1.,force.sum())
        free_residual = np.linalg.norm((p.K@u-rhs)[p.mask],np.inf)/max(1.,force.sum())
        result = dict(advance_m=float(advance),vertical_N=2*force.sum(),
                      horizontal_N=2*force.sum()*self.ratio,edge_m=u[0],
                      peak_Pa=stress[peak],index=stress[peak]/p.sheet.flexural,
                      peak_x_m=p.cx[peak],peak_y_m=p.cy[peak],
                      contact_m2=2*self.area[pressure>0].sum(),
                      capped_m2=2*self.area[pressure>=cap].sum(),
                      projected_pressure_Pa=pressure.max(),iterations=it,
                      residual=rel,vertical_balance=balance,linear_residual=free_residual)
        if not np.isfinite(list(result.values())).all():
            raise FloatingPointError("non-finite equilibrium")
        return result,u,stress

    def failure(self, tolerance=1e-5):
        """First bracket on a 25 mm survey, refined by bisection."""
        if not 1e-8<=tolerance<=.001:
            raise ValueError("invalid bracket tolerance")
        history=[]
        lo=0.
        for i in range(1,61):
            hi=i/40
            summary,_,_=self.evaluate(hi)
            history.append(summary)
            if summary["index"]>=1:
                break
            lo=hi
        else:
            raise ArithmeticError("failure not bracketed within wedge footprint")
        while hi-lo>tolerance:
            mid=(lo+hi)/2
            row,_,_=self.evaluate(mid)
            if row["index"]>=1:
                hi=mid
            else:
                lo=mid
        row,u,stress=self.evaluate(hi)
        row['bracket_m']=[lo,hi]
        return row,history[:-1]+[row],u,stress
