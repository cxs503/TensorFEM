"""Axisymmetric shallow cylindrical shell strip, condensed axial displacement.

Unit circumferential width, simply supported radial ends, nu=0, Donnell-type
axial bending and hoop membrane energy. CPU FP64 verification model, not a
full shell element or a general shell buckling qualification.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.func import grad_and_value, jacrev

from .plate_buckling_hermite import hermite_cubic_1d


class ShallowShellStrip:
    """Radial Hermite DOFs [w, dw/dx] per node, with endpoint w fixed.

    Axial shortening is positive in compression. Axial equilibrium is exactly
    condensed before discretizing w; all three backends use this same energy.
    A=E*t, D=E*t^3/12 are stiffnesses per unit width for nu=0.
    """

    def __init__(self, elements, *, length=1., membrane=100., bending=1/1200, curvature=.1):
        if (type(elements) is not int or elements < 2 or not all(
                math.isfinite(x) and x > 0 for x in (length, membrane, bending))
                or not math.isfinite(curvature) or curvature < 0):
            raise ValueError('invalid mesh or shell parameters')
        self.elements, self.length = elements, length
        self.A, self.D, self.curvature = membrane, bending, curvature
        self.nodes = torch.linspace(0, length, elements+1, dtype=torch.float64)
        self.free = torch.arange(2*(elements+1))
        self.free = self.free[(self.free != 0) & (self.free != 2*elements)]
        h = length/elements
        p, weights = np.polynomial.legendre.leggauss(4)
        k, g = np.zeros((4,4)), np.zeros((4,4))
        for x, weight in zip(p, weights):
            N, B, C = hermite_cubic_1d(float((x+1)/2), h)
            k += h*weight/2*(bending*np.outer(C,C)+membrane*curvature**2*np.outer(N,N))
            g += h*weight/2*np.outer(B,B)
        size = 2*(elements+1)
        K, G = torch.zeros((size,size),dtype=torch.float64), torch.zeros((size,size),dtype=torch.float64)
        for e in range(elements):
            s = slice(2*e,2*e+4)
            K[s,s] += torch.from_numpy(k)
            G[s,s] += torch.from_numpy(g)
        self.K, self.G = K[self.free][:,self.free], G[self.free][:,self.free]

    def _check(self, q, shortening):
        if (q.shape != (len(self.free),) or q.dtype != torch.float64 or q.device.type != 'cpu'
                or not bool(torch.isfinite(q).all()) or not math.isfinite(shortening)):
            raise ValueError('finite CPU FP64 free DOFs and shortening required')

    def energy(self, q, shortening):
        e = .5*q@self.G@q-shortening
        return .5*q@self.K@q+.5*self.A/self.length*e.square()

    def force(self, q, shortening):
        g = q@self.G
        e = .5*(q*g).sum(-1)-shortening
        return q@self.K+(self.A/self.length*e)[...,None]*g

    def response(self, q, shortening, *, backend='analytic', fd_step=1e-6):
        self._check(q, shortening)
        if backend == 'analytic':
            g = self.G@q
            n = self.A/self.length*(.5*q@g-shortening)
            return self.energy(q,shortening), self.force(q,shortening), self.K+n*self.G+self.A/self.length*torch.outer(g,g)
        if backend == 'ad':
            fn = grad_and_value(lambda x: self.energy(x,shortening))
            def with_aux(x):
                f, e = fn(x)
                return f, (e, f)
            K, (e, f) = jacrev(with_aux,has_aux=True)(q)
            return e, f, K
        if backend != 'fd' or not math.isfinite(fd_step) or fd_step <= 0:
            raise ValueError('unknown backend or invalid FD step')
        h = fd_step*q.abs().clamp_min(1.)
        d = torch.diag(h)
        K = ((self.force(q+d,shortening)-self.force(q-d,shortening))/(2*h[:,None])).T
        return self.energy(q,shortening), self.force(q,shortening), K

    def critical(self, *, backend='analytic'):
        """Lowest generalized eigenvalue of K0 v = Ncrit G v."""
        zero = torch.zeros_like(self.free,dtype=torch.float64)
        K = self.response(zero,0.,backend=backend)[2]
        L = torch.linalg.cholesky(self.G)
        left = torch.linalg.solve_triangular(L,K,upper=False)
        reduced = torch.linalg.solve_triangular(L,left.T,upper=False).T
        return float(torch.linalg.eigvalsh((reduced+reduced.T)/2)[0])

    def continuous_critical(self):
        """Independent sine-mode minimum of the shallow-shell strip PDE."""
        optimum = (self.A*self.curvature**2/self.D)**.25*self.length/math.pi
        candidates = (max(1,math.floor(optimum)),max(1,math.ceil(optimum)))
        return min((self.D*(m*math.pi/self.length)**2+self.A*self.curvature**2/(m*math.pi/self.length)**2,m)
                   for m in candidates)

    def sine(self, mode, amplitude):
        k = mode*math.pi/self.length
        return torch.stack((amplitude*torch.sin(k*self.nodes),amplitude*k*torch.cos(k*self.nodes)),1).flatten()[self.free]

    def displacement(self,q):
        full = q.new_zeros(2*(self.elements+1))
        full[self.free] = q
        return full[::2]

    def solve(self, shortening, initial, *, backend='analytic', tol=1e-10, max_iterations=30,
              require_stable=True):
        """Displacement-controlled Newton path; reject unstable roots by default."""
        self._check(initial, shortening)
        if not math.isfinite(tol) or tol <= 0 or max_iterations < 1:
            raise ValueError('invalid solver controls')
        q = initial.clone()
        history = []
        for _ in range(max_iterations+1):
            e,f,K = self.response(q,shortening,backend=backend)
            rn = float(torch.linalg.vector_norm(f))
            history.append(rn)
            if rn <= tol:
                lam = float(torch.linalg.eigvalsh((K+K.T)/2)[0])
                if require_stable and lam <= 0:
                    raise RuntimeError('nonpositive tangent at converged equilibrium')
                reaction = self.A/self.length*(shortening-.5*float(q@self.G@q))
                return q, dict(residual=rn,iterations=len(history)-1,history=history,
                               minimum_eigenvalue=lam,reaction=reaction,energy=float(e))
            if len(history) > max_iterations or not math.isfinite(rn):
                break
            d = torch.linalg.solve(K,-f)
            for ls in range(16):
                trial = q+.5**ls*d
                if float(torch.linalg.vector_norm(self.force(trial,shortening))) < rn:
                    q = trial
                    break
            else:
                raise RuntimeError('line search failed')
        raise RuntimeError(f'Newton iteration cap: {history[-1]}')
