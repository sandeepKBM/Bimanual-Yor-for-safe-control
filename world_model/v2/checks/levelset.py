"""checks/levelset.py -- level-set sampling of a pass/fail margin: bisection along rays from a passing anchor.  PURE (numpy only; no physics).

USE: picks knob values and FALSIFIES (a found failing point is a counterexample).  It is NOT a certificate: every result carries guarantee = "sampled" and the note below.

    ray_bisect(f, box, anchor, n_rays, tol, max_evals, seed) -> LevelSet     boundary of {x in box : f(x) >= 0} along rays from `anchor`
    grid_scan(f, box, n_per_dim) -> GridScan                                   the reference grid (same f, same box)
    grid_boundary_points(grid) -> (m, d) array                                 edge crossings of a grid scan (linear in the margin if f is float, else the edge midpoint)
    boundary_distance(points_a, points_b, box) -> float                        max over a of the distance to the nearest b, in box-normalized units

f(x) -> float margin (>= 0 passes) or bool (True passes); x is a numpy array in box coordinates.  box = [(lo, hi)] per dimension.

Geometry: all work is in box-normalized coordinates u = (x - lo) / (hi - lo) in [0, 1]^d; `tol` and every distance are in those units.  Rays are the 2d axis directions first, then
seeded quasi-random directions (a seeded Kronecker sequence mapped through the normal quantile, so n_rays directions cover the sphere evenly; deterministic for a seed).  Per ray the box exit point
is evaluated; if it passes, "no crossing inside the box" is recorded; else the bracket [anchor, exit] is bisected until its length < tol.  f is memoized per point (rounded to 1e-12).

ASSUMED (not proven): f changes sign at most once along a ray between the samples taken (monotone along the ray).  `n_check` interior points per ray test this: after the bracket is found,
points are evaluated on the pass side (must pass) and beyond the failing end (must fail); for a ray with no crossing, interior points (must pass).  A violation is listed in
`nonmonotone_rays` (the ray crosses the level set more than once, or a region is missed).  Detection is itself sampled: a pocket narrower than the check spacing is not seen.
A non-star-shaped passing set (seen from the anchor) can only be partly mapped by rays; the boundary points found are the FIRST crossing the bisection locks onto, not necessarily the first along the ray.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NOTE = "falsifier/value-picker, not a certificate; a monotone-along-ray assumption is used between samples (ASSUMED)"
GUARANTEE = "sampled"


def _is_bool(v):
    return isinstance(v, (bool, np.bool_))


class _Memo:
    """f in normalized coordinates, memoized; counts distinct evaluations."""

    def __init__(self, f, box):
        self.f, self.lo = f, np.array([b[0] for b in box], float)
        self.span = np.array([b[1] - b[0] for b in box], float)
        if np.any(self.span <= 0):
            raise ValueError("box: every (lo, hi) needs hi > lo")
        self.cache, self.n = {}, 0
        self.passes, self.fails = [], []

    def x(self, u):
        return self.lo + np.asarray(u, float) * self.span

    def margin(self, u):
        u = np.clip(np.asarray(u, float), 0.0, 1.0)
        k = tuple(np.round(u, 12))
        if k in self.cache:
            return self.cache[k]
        v = self.f(self.x(u))
        m = (0.0 if v else -1.0) if _is_bool(v) else float(v)
        self.cache[k] = m
        self.n += 1
        (self.passes if m >= 0 else self.fails).append(self.x(u))
        return m

    def ok(self, u):
        return self.margin(u) >= 0


def _directions(d, n_rays, seed):
    """axis directions (+e_i, -e_i), then seeded quasi-random unit vectors; the first n_rays of the list."""
    out = []
    for i in range(d):
        for s in (1.0, -1.0):
            e = np.zeros(d); e[i] = s; out.append(e)
    if d > 1 and len(out) < n_rays:
        rng = np.random.default_rng(seed)
        alpha = (np.arange(1, d + 1) * 0.6180339887498949) % 1.0          # Kronecker-type increments, then a seeded random shift
        shift = rng.random(d)
        k = 0
        while len(out) < n_rays:
            k += 1
            p = np.clip((shift + k * alpha) % 1.0, 1e-9, 1 - 1e-9)
            z = np.sqrt(2.0) * _erfinv(2.0 * p - 1.0)
            nz = np.linalg.norm(z)
            if nz > 1e-12:
                out.append(z / nz)
    return out[:n_rays]


def _erfinv(y):
    """erfinv by Newton iterations on math.erf (numpy has none); y in (-1, 1) array."""
    y = np.asarray(y, float)
    x = np.sign(y) * np.sqrt(-np.log(np.maximum(1.0 - y * y, 1e-300))) * 0.8        # rough start
    for _ in range(30):
        e = np.array([math.erf(v) for v in np.atleast_1d(x)]).reshape(np.shape(x))
        x = x - (e - y) / (2.0 / math.sqrt(math.pi) * np.exp(-x * x))
    return x


def _t_exit(a, dvec):
    """largest t >= 0 with a + t*dvec in [0, 1]^d."""
    t = np.inf
    for ai, di in zip(a, dvec):
        if di > 1e-15:
            t = min(t, (1.0 - ai) / di)
        elif di < -1e-15:
            t = min(t, (0.0 - ai) / di)
    return float(t)


@dataclass
class LevelSet:
    guarantee: str = GUARANTEE
    note: str = NOTE
    box: list = field(default_factory=list)
    anchor: list = field(default_factory=list)
    anchor_fails: bool = False
    boundary: list = field(default_factory=list)          # dicts: x (midpoint of the final bracket), x_pass, x_fail, direction (unit, normalized coords), width (normalized length), t_pass, t_fail
    no_crossing: list = field(default_factory=list)       # dicts: direction, x_exit (the box exit point passes)
    nonmonotone_rays: list = field(default_factory=list)  # dicts: direction, kind, x (the offending interior point)
    passes: list = field(default_factory=list)            # every distinct evaluated point that passed / failed
    fails: list = field(default_factory=list)
    n_evals: int = 0
    n_rays: int = 0
    tol: float = 0.0
    max_evals: int | None = None
    truncated: bool = False                                # max_evals reached: later rays were skipped or left with a wide bracket
    seed: int = 0

    def boundary_points(self):
        return np.array([b["x"] for b in self.boundary], float).reshape(-1, len(self.box))

    def to_dict(self):
        def cv(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            if isinstance(o, dict):
                return {k: cv(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [cv(v) for v in o]
            return o
        return cv(dict(self.__dict__))


def ray_bisect(f, box, anchor, n_rays=16, tol=1e-3, max_evals=None, seed=0, n_check=2, inward_only=False) -> LevelSet:
    """boundary of {f >= 0} along n_rays rays from `anchor` (box coordinates).  See the module docstring (sampled, ASSUMED monotone along each ray).
    max_evals: stop (truncated=True) when this many distinct evaluations are used; n_check: interior points per ray for the non-monotone check (0 = off).
    inward_only: an anchor on a box face / corner: every direction component that points out of the box is reflected inward (so no ray is wasted on a zero-length exit; duplicates after the
    reflection are dropped).  The rays are still n_rays in number before the dedupe."""
    box = [tuple(map(float, b)) for b in box]
    d = len(box)
    m = _Memo(f, box)
    anchor = np.asarray(anchor, float)
    ua = np.clip((anchor - m.lo) / m.span, 0.0, 1.0)
    ls = LevelSet(box=[list(b) for b in box], anchor=anchor.tolist(), tol=float(tol), max_evals=max_evals, seed=int(seed), n_rays=int(n_rays))
    if not m.ok(ua):
        ls.anchor_fails = True
        ls.n_evals, ls.passes, ls.fails = m.n, m.passes, m.fails
        return ls

    def budget():
        return max_evals is not None and m.n >= max_evals

    dirs, seen = [], set()
    for dvec in _directions(d, n_rays, seed):
        if inward_only:
            dvec = np.where(ua <= 1e-9, np.abs(dvec), np.where(ua >= 1 - 1e-9, -np.abs(dvec), dvec))
            k = tuple(np.round(dvec, 9))
            if k in seen:
                continue
            seen.add(k)
        dirs.append(dvec)
    for dvec in dirs:
        if budget():
            ls.truncated = True
            break
        te = _t_exit(ua, dvec)
        if te < 1e-12:                       # the anchor sits on the face this ray leaves through
            continue
        ue = ua + te * dvec
        dd = dvec.tolist()
        if m.ok(ue):
            ls.no_crossing.append(dict(direction=dd, x_exit=m.x(ue).tolist()))
            for fr in (np.linspace(0, 1, n_check + 2)[1:-1] if n_check and not budget() else []):
                if not m.ok(ua + fr * te * dvec):
                    ls.nonmonotone_rays.append(dict(direction=dd, kind="interior fails on a ray whose exit passes", x=m.x(ua + fr * te * dvec).tolist()))
                    break
            continue
        lo, hi = 0.0, te
        while hi - lo >= tol and not budget():
            mid = 0.5 * (lo + hi)
            if m.ok(ua + mid * dvec):
                lo = mid
            else:
                hi = mid
        if hi - lo >= tol:
            ls.truncated = True
        xp, xf = ua + lo * dvec, ua + hi * dvec
        ls.boundary.append(dict(x=m.x(0.5 * (xp + xf)).tolist(), x_pass=m.x(xp).tolist(), x_fail=m.x(xf).tolist(), direction=dd, width=float(hi - lo), t_pass=float(lo), t_fail=float(hi)))
        for fr in (np.linspace(0, 1, n_check + 2)[1:-1] if n_check and not budget() else []):
            u1 = ua + fr * lo * dvec                          # before the pass end: must pass
            if lo > 0 and not m.ok(u1):
                ls.nonmonotone_rays.append(dict(direction=dd, kind="fail before the boundary", x=m.x(u1).tolist()))
                break
            u2 = ua + (hi + fr * (te - hi)) * dvec            # beyond the fail end: must fail
            if te - hi > 0 and m.ok(u2):
                ls.nonmonotone_rays.append(dict(direction=dd, kind="pass beyond the boundary (second crossing)", x=m.x(u2).tolist()))
                break
    ls.n_evals, ls.passes, ls.fails = m.n, m.passes, m.fails
    return ls


@dataclass
class GridScan:
    box: list
    n_per_dim: int
    axes: list
    values: np.ndarray            # margins (bool f -> 0 / -1), shape (n,)*d
    n_evals: int
    guarantee: str = GUARANTEE
    note: str = "reference grid: samples only the nodes; the boundary between nodes is interpolated"

    @property
    def passed(self):
        return self.values >= 0


def grid_scan(f, box, n_per_dim) -> GridScan:
    box = [tuple(map(float, b)) for b in box]
    axes = [np.linspace(lo, hi, int(n_per_dim)) for lo, hi in box]
    shape = tuple(len(a) for a in axes)
    vals = np.zeros(shape)
    for idx in np.ndindex(*shape):
        v = f(np.array([axes[i][j] for i, j in enumerate(idx)]))
        vals[idx] = (0.0 if v else -1.0) if _is_bool(v) else float(v)
    return GridScan(box=[list(b) for b in box], n_per_dim=int(n_per_dim), axes=[a.tolist() for a in axes], values=vals, n_evals=int(vals.size))


def grid_boundary_points(g: GridScan):
    """one point per grid edge whose end nodes differ in pass/fail, at the linear zero of the margin (the edge midpoint if the margins are the 0 / -1 of a bool f)."""
    d = len(g.axes)
    ax = [np.asarray(a) for a in g.axes]
    pts = []
    for idx in np.ndindex(*g.values.shape):
        for dim in range(d):
            j = list(idx)
            j[dim] += 1
            if j[dim] >= g.values.shape[dim]:
                continue
            j = tuple(j)
            v0, v1 = g.values[idx], g.values[j]
            if (v0 >= 0) == (v1 >= 0):
                continue
            tt = 0.5 if (v0 in (0.0, -1.0) and v1 in (0.0, -1.0)) else abs(v0) / (abs(v0) + abs(v1))
            p = np.array([ax[i][idx[i]] for i in range(d)])
            p[dim] = ax[dim][idx[dim]] + tt * (ax[dim][j[dim]] - ax[dim][idx[dim]])
            pts.append(p)
    return np.array(pts, float).reshape(-1, d)


def boundary_distance(points_a, points_b, box) -> float:
    """max over a in points_a of the distance to the nearest point of points_b, box-normalized (inf if points_b is empty, 0.0 if points_a is empty)."""
    a, b = np.asarray(points_a, float), np.asarray(points_b, float)
    if len(a) == 0:
        return 0.0
    if len(b) == 0:
        return float("inf")
    lo = np.array([x[0] for x in box], float)
    span = np.array([x[1] - x[0] for x in box], float)
    an, bn = (a - lo) / span, (b - lo) / span
    dist = np.sqrt(((an[:, None, :] - bn[None, :, :]) ** 2).sum(-1))
    return float(dist.min(axis=1).max())
