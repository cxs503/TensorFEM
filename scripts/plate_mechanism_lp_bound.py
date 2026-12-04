"""Discrete Johansen (yield-line) mechanism optimisation for plate collapse.

The rigid-plastic collapse pressure of a plate is bounded from above by the
virtual work of *any* kinematically admissible mechanism::

    p_u <= sum_hinges m_p |theta| l  /  int_patch w dA

For a piecewise-linear surface (``w = 0`` on the simple-support boundary) the
dissipation is exactly concentrated on the interior edges of the triangulation
-- each such edge is a hinge of measured rotation and length, the facets are
planes so a hinge carries no twisting rate -- hence the ratio is *exact* for the
discrete mechanism and every number this module returns is a valid upper bound
(the surface itself is admissible).

Minimising that ratio under the normalisation ``int_patch w dA = 1`` is a linear
program (the dissipation is a sum of absolute values of linear forms), solved
here with HiGHS through ``scipy.optimize.linprog``.  The discretisation is a
*restriction* of the admissible set, so nested refinement cannot increase the LP value. Each computed mechanism
provides an upper bound, including on meshes that cut the patch boundary.

Why this module exists (verification context, GAP-PP-3)
------------------------------------------------------
The closed-form yield-line bound of ``plate_patch_plastic_limit`` uses one
hand-written mechanism family; this module optimises over *all* piecewise
linear mechanisms of a grid, so it is an independent yardstick for that bound
and for FE limit loads.  Two consequences found with it:

* on a uniformly loaded simply supported **square** plate the LP returns
  ``24 m_p/a^2`` -- the exact Johansen collapse load -- to four significant
  digits, which is the regression anchor used in the tests;
* on the patch-loaded anchor geometry the pyramid mechanism is *not* a grid
  mechanism (its ridge lines are not grid edges), so at reachable resolutions
  the LP bound (``63.3 m_p``) is looser than the closed form (``54.86 m_p``):
  the LP confirms the closed-form bound is the better reported reference and
  does not tighten the GAP-PP-3 bracket.

Assembly defect this module is written against
----------------------------------------------
The hinge rotation rate across a shared edge is ``theta = |s1 - s2|`` with
``s_i`` the normal slope of triangle ``i``; summing the two triangles'
coefficient vectors instead of subtracting them is a *silent* mistake: the
coefficients cancel at the shared nodes of any symmetric configuration and the
LP then reports a mechanism with zero dissipation (``p_u = 0``).  The tests
compare every hinge row against an independently computed dihedral angle, so
that sign slip cannot come back.
"""
from __future__ import annotations

import math

import numpy as np

try:  # pragma: no cover - exercised by the absence test only
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
except ImportError as exc:  # pragma: no cover
    linprog = None
    _SCIPY_ERROR = exc


def _triangulation(nx: int, ny: int) -> list[tuple[int, int, int]]:
    """Checkerboard diagonal split; every triangle is counter-clockwise."""
    tris: list[tuple[int, int, int]] = []

    def nid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    for j in range(ny):
        for i in range(nx):
            n00, n10 = nid(i, j), nid(i + 1, j)
            n01, n11 = nid(i, j + 1), nid(i + 1, j + 1)
            if (i + j) % 2 == 0:
                tris.append((n00, n10, n11))
                tris.append((n00, n11, n01))
            else:
                tris.append((n00, n10, n01))
                tris.append((n10, n11, n01))
    return tris


def _clip_load_weights(pts: np.ndarray, x1: float, x2: float, y1: float, y2: float) -> np.ndarray:
    """Integrals of the three linear basis functions on the loaded polygon."""
    poly = [np.r_[point, basis] for point, basis in zip(pts, np.eye(3))]
    for axis, bound, keep_greater in ((0, x1, True), (0, x2, False),
                                      (1, y1, True), (1, y2, False)):
        if not poly:
            return np.zeros(3)
        out = []
        n = len(poly)
        for k in range(n):
            cur, nxt = poly[k], poly[(k + 1) % n]
            cin = cur[axis] >= bound if keep_greater else cur[axis] <= bound
            nin = nxt[axis] >= bound if keep_greater else nxt[axis] <= bound
            if cin:
                out.append(cur)
            if cin != nin:
                denom = nxt[axis] - cur[axis]
                t = (bound - cur[axis]) / denom if denom else 0.0
                out.append(cur + t * (nxt - cur))
        poly = out
    weights = np.zeros(3)
    for i in range(1, len(poly) - 1):
        a, b, c = poly[0], poly[i], poly[i + 1]
        area = 0.5 * abs((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))
        weights += (area / 3.0) * (a[2:] + b[2:] + c[2:])
    return weights


def _clip_area(pts: np.ndarray, x1: float, x2: float, y1: float, y2: float) -> float:
    """Area of the triangle inside the rectangle, by partition of unity."""
    return float(_clip_load_weights(pts, x1, x2, y1, y2).sum())


def _gradient_matrix(P: np.ndarray) -> np.ndarray:
    """Rows: d/dw_k of (dw/dx, dw/dy) for a linear triangle."""
    A2 = ((P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1])
          - (P[2, 0] - P[0, 0]) * (P[1, 1] - P[0, 1]))
    coef = np.zeros((3, 2))
    for k in range(3):
        pa, pb = P[(k + 1) % 3], P[(k + 2) % 3]
        coef[k, 0] = (pa[1] - pb[1]) / A2
        coef[k, 1] = (pb[0] - pa[0]) / A2
    return coef


def mechanism_upper_bound(a: float, b: float, mp: float, patch: tuple[float, float],
                          *, nx: int = 16, ny: int = 8) -> dict:
    """Tightest piecewise-linear mechanism upper bound on ``nx x ny`` triangles."""
    if linprog is None:  # pragma: no cover
        raise RuntimeError("scipy is required for the mechanism LP") from _SCIPY_ERROR
    if not (a > 0 and b > 0 and mp > 0 and nx >= 2 and ny >= 2):
        raise ValueError("a, b, mp must be positive and nx, ny >= 2")
    u, v = patch
    if not (0 < u <= a and 0 < v <= b):
        raise ValueError("patch must lie inside the plate")
    xs, ys = np.linspace(0.0, a, nx + 1), np.linspace(0.0, b, ny + 1)
    nodes = np.array([(x, y) for y in ys for x in xs])
    tris = _triangulation(nx, ny)
    result = _mesh_upper_bound(a, b, mp, patch, nodes, tris)
    return dict(result, nx=nx, ny=ny)


def _fit_patch_edges(nodes, triangles, a, b, patch):
    """Split ridge facets along the centred rectangular load, sharing intersection nodes."""
    polygons = list(triangles)
    for axis, span, width in ((0, a, patch[0]), (1, b, patch[1])):
        if width == span:
            continue
        for bound in ((span-width)/2, (span+width)/2):
            intersections = {}
            split = []
            for polygon in polygons:
                values = [nodes[i][axis] - bound for i in polygon]
                if min(values) >= 0 or max(values) <= 0:
                    split.append(polygon)
                    continue
                lower, upper = [], []
                for k, start in enumerate(polygon):
                    end = polygon[(k+1) % len(polygon)]
                    left, right = values[k], values[(k+1) % len(polygon)]
                    if left <= 0:
                        lower.append(start)
                    if left >= 0:
                        upper.append(start)
                    if (left < 0 < right) or (right < 0 < left):
                        edge = tuple(sorted((start, end)))
                        if edge not in intersections:
                            point = list(nodes[start])
                            j = 1-axis
                            point[j] += (nodes[end][j]-point[j]) * (left/(left-right))
                            point[axis] = bound
                            intersections[edge] = len(nodes)
                            nodes.append(tuple(point))
                        lower.append(intersections[edge])
                        upper.append(intersections[edge])
                split.extend((lower, upper))
            polygons = split
    fitted = []
    for polygon in polygons:
        if len(polygon) == 3:
            fitted.append(tuple(polygon))
            continue
        centre = len(nodes)
        nodes.append(tuple(np.mean([nodes[i] for i in polygon], axis=0)))
        fitted.extend((p, polygon[(i+1) % len(polygon)], centre) for i,p in enumerate(polygon))
    return fitted


def ridge_mechanism_upper_bound(a: float, b: float, mp: float, patch: tuple[float, float],
                               ridge_end_distance: float, *, levels: int = 0,
                               fit_patch_edges: bool = False, ridge_axis: str = "x") -> dict:
    """Optimize all free deflections on nested triangles fitted to an x- or y-directed ridge."""
    d = ridge_end_distance
    if ridge_axis not in ("x","y"):
        raise ValueError("ridge axis must be x or y")
    length,width = (a,b) if ridge_axis=="x" else (b,a)
    if not (0 < d <= length/2 and mp > 0 and width > 0
            and 0 < patch[0] <= a and 0 < patch[1] <= b):
        raise ValueError("invalid plate, patch or ridge dimensions")
    if not isinstance(levels, int) or levels < 0:
        raise ValueError("refinement levels must be a nonnegative integer")
    nodes = [(0., 0.), (length, 0.), (length, width), (0., width), (d, width/2)]
    if d == length/2:
        tris = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    else:
        nodes.append((length-d, width/2))
        tris = [(0, 1, 5), (0, 5, 4), (1, 2, 5),
                (2, 3, 4), (2, 4, 5), (3, 0, 4)]
    if ridge_axis == "y":
        nodes = [(y,x) for x,y in nodes]
        tris = [(p,r,q) for p,q,r in tris]
    if fit_patch_edges:
        tris = _fit_patch_edges(nodes, tris, a, b, patch)
    for _ in range(levels):
        midpoints = {}
        refined = []
        for p, q, r in tris:
            mids = []
            for start, end in ((p,q), (q,r), (r,p)):
                edge = tuple(sorted((start,end)))
                if edge not in midpoints:
                    midpoints[edge] = len(nodes)
                    nodes.append(tuple((x+y)/2 for x,y in zip(nodes[start],nodes[end])))
                mids.append(midpoints[edge])
            pq, qr, rp = mids
            centre = len(nodes)
            nodes.append(tuple(sum(coords)/3 for coords in zip(nodes[p],nodes[q],nodes[r])))
            refined.extend(((p,pq,centre), (pq,q,centre), (q,qr,centre),
                            (qr,r,centre), (r,rp,centre), (rp,p,centre)))
        tris = refined
    return _mesh_upper_bound(a, b, mp, patch, np.asarray(nodes), tris)


def _mesh_upper_bound(a, b, mp, patch, nodes, tris):
    if linprog is None:
        raise RuntimeError("scipy is required for the mechanism LP") from _SCIPY_ERROR
    u, v = patch
    x1, x2 = 0.5 * (a - u), 0.5 * (a + u)
    y1, y2 = 0.5 * (b - v), 0.5 * (b + v)
    on_boundary = np.array([x <= 0.0 or x >= a or y <= 0.0 or y >= b
                            for x, y in nodes])
    free = np.where(~on_boundary)[0]
    col = {int(n): k for k, n in enumerate(free)}
    nw = len(free)

    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ti, t in enumerate(tris):
        for k in range(3):
            p, q, r = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            edge_map.setdefault((min(p, q), max(p, q)), []).append((ti, r))
    hinges = [(k, v) for k, v in edge_map.items() if len(v) == 2]

    grads = [_gradient_matrix(nodes[list(t)]) for t in tris]
    n_hinge = len(hinges)
    nvar = nw + n_hinge
    cost = np.zeros(nvar)
    indices, columns, coefficients = [], [], []
    for k, ((p, q), members) in enumerate(hinges):
        length = math.dist(nodes[p], nodes[q])
        cost[nw + k] = mp * length
        normal = np.array([nodes[q][1]-nodes[p][1], nodes[p][0]-nodes[q][0]]) / length
        for side, (ti, _) in enumerate(members):
            sign = 1.0 if side == 0 else -1.0
            for local, gid in enumerate(tris[ti]):
                if gid in col:
                    slope = sign * float(grads[ti][local] @ normal)
                    indices.extend((2*k, 2*k+1))
                    columns.extend((col[gid], col[gid]))
                    coefficients.extend((slope, -slope))
        indices.extend((2*k, 2*k+1))
        columns.extend((nw+k, nw+k))
        coefficients.extend((-1., -1.))
    inequalities = coo_matrix((coefficients, (indices, columns)),
                              shape=(2*n_hinge, nvar)).tocsr()

    work = np.zeros((1, nvar))
    for ti, t in enumerate(tris):
        P = nodes[list(t)]
        weights = _clip_load_weights(P, x1, x2, y1, y2)
        for gid, weight in zip(t, weights):
            if gid in col:
                work[0, col[gid]] += weight
    res = linprog(cost, A_ub=inequalities, b_ub=np.zeros(2*n_hinge),
                  A_eq=work, b_eq=np.array([1.0]),
                  bounds=[(None, None)] * nw + [(0.0, None)] * n_hinge,
                  method="highs")
    if not res.success:
        raise RuntimeError(f"mechanism LP failed: {res.message}")
    w = np.zeros(len(nodes))
    w[free] = res.x[:nw]
    return {"pressure": float(res.fun), "m_p": float(mp),
            "hinges": n_hinge, "w": w, "nodes": nodes, "tris": tris,
            "hinge_list": hinges, "grads": grads,
            "slacks": np.asarray(res.x[nw:], dtype=float)}


def reconstructed_hinge_work(result: dict) -> tuple[float,float]:
    """Reconstruct total hinge rotation times length and the largest LP slack error."""
    nodes, w = result["nodes"], result["w"]
    slopes = []
    for triangle in result["tris"]:
        ids = list(triangle)
        plane = np.column_stack((nodes[ids], np.ones(3)))
        slopes.append(np.linalg.solve(plane, w[ids])[:2])
    worst = 0.
    rotation_length = 0.
    for ((p,q), members), slack in zip(result["hinge_list"], result["slacks"], strict=True):
        (left, _), (right, _) = members
        jump = np.linalg.norm(slopes[left] - slopes[right])
        worst = max(worst, abs(float(jump - slack)))
        rotation_length += math.dist(nodes[p],nodes[q])*jump
    return rotation_length,worst


def dihedral_check(result: dict) -> float:
    """Maximum difference between a hinge slack and the jump of the reconstructed slopes."""
    return reconstructed_hinge_work(result)[1]


def _main() -> int:  # pragma: no cover - manual driver
    for n in (8, 16, 24):
        print(f"square plate full load n={n}: p/mp = "
              f"{mechanism_upper_bound(1.0, 1.0, 1.0, (1.0, 1.0), nx=n, ny=n)['pressure']:.4f}"
              "  (exact 24)")
    for nx, ny in ((16, 8), (24, 12)):
        r = mechanism_upper_bound(2.0, 1.0, 1.0, (0.5, 0.5), nx=nx, ny=ny)
        print(f"anchor patch {nx}x{ny}: p/mp = {r['pressure']:.3f} "
              "(closed-form pyramid 54.857, strip lower 15.238)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())