"""teleop/occ_extra.py -- add the bodies the house occupancy grid does not know to the shield's grid (bug B21).  SIMULATION ONLY.

The house grid (house/nav.build_occupancy, cached) is a raster of the STATIC house.  Everything the pick task adds at build time is missing from it: the pick table,
the hand-off slabs (`tp_counter`, `tp_desk`), the `pp_*` props.  The furniture the props stand on IS in the house grid (ray raster of every collision geom with a top
above 0.04 m and a bottom below 1.15 m); `augment` unions it again from the MJCF so the grid does not depend on that.

`augment(grid, m, d, bodies)` rasterizes the collision geoms of `bodies` (their xy convex hull at the CURRENT pose in `d`) into a COPY of the grid and recomputes the
EDT.  Static at build: a prop the robot lifts keeps its start footprint marked (conservative; the cell never clears), and what the arms carry is not modelled by the
grid at all (the shield's tray/cup rows handle the tray; a lifted prop is above the chassis box the pick-mode wall rows use, see shield.ShieldCfg.fp_wall).
"""
from __future__ import annotations

import dataclasses
import math
import re

import numpy as np
import mujoco
from scipy import ndimage

from world_model.v2.backends.house import nav as N
from world_model.v2.backends.house.teleop import geom as GM

Z_BASE = N.Z_BASE            # geoms whose top is below this are not obstacles (as the house grid)
ROBOT_TOP = N.ROBOT_TOP      # geoms that start above this are not in the robot's band


def pick_bodies(m, extra_names=()):
    """ids of the bodies the pick task adds: the pick table, the hand-off slabs, the `pp_*` props, plus `extra_names` (exact body names, e.g. furniture tops)."""
    ids = []
    for b in range(m.nbody):
        nm = m.body(b).name or ""
        if nm in ("pickt_table", "tp_counter", "tp_desk") or re.fullmatch(r"pp_\w+", nm) or nm in extra_names:
            ids.append(b)
    return ids


def geom_xy_hull(m, d, g):
    """world-xy convex polygon (k, 2) containing collision geom g, or None when g is not an obstacle in the robot band."""
    if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
        return None
    R = d.geom_xmat[g].reshape(3, 3)
    p = GM._local_points(m, g) @ R.T + d.geom_xpos[g]
    if p[:, 2].max() <= Z_BASE or p[:, 2].min() >= ROBOT_TOP:
        return None
    xy = p[:, :2]
    try:
        from scipy.spatial import ConvexHull
        return xy[ConvexHull(xy).vertices]
    except Exception:                                   # degenerate (a vertical sliver): its xy bounding box
        lo, hi = xy.min(0), xy.max(0)
        return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])


def _fill(poly, grid, occ):
    """mark the grid cells whose centre lies in the convex polygon `poly` (counter-clockwise from ConvexHull)."""
    x0, x1 = poly[:, 0].min(), poly[:, 0].max()
    y0, y1 = poly[:, 1].min(), poly[:, 1].max()
    ny, nx = occ.shape
    ix0, ix1 = max(int(math.floor((x0 - grid.x0) / grid.res)), 0), min(int(math.ceil((x1 - grid.x0) / grid.res)), nx - 1)
    iy0, iy1 = max(int(math.floor((y0 - grid.y0) / grid.res)), 0), min(int(math.ceil((y1 - grid.y0) / grid.res)), ny - 1)
    if ix1 < ix0 or iy1 < iy0:
        return 0
    xs = grid.x0 + (np.arange(ix0, ix1 + 1) + 0.5) * grid.res
    ys = grid.y0 + (np.arange(iy0, iy1 + 1) + 0.5) * grid.res
    X, Y = np.meshgrid(xs, ys)
    inside = np.ones(X.shape, bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):                 # ConvexHull.vertices is counter-clockwise in 2-D
        e = b - a
        inside &= (e[0] * (Y - a[1]) - e[1] * (X - a[0])) >= -1e-9
    occ[iy0:iy1 + 1, ix0:ix1 + 1] |= inside
    return int(inside.sum())


def rasterize(grid, m, d, bodies):
    """bool [ny, nx] mask of the cells covered by the collision geoms of `bodies`."""
    mask = np.zeros_like(grid.occ, bool)
    bset = {int(b) for b in bodies}
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in bset:
            continue
        poly = geom_xy_hull(m, d, g)
        if poly is not None:
            _fill(poly, grid, mask)
    return mask


def augment(grid, m, d, bodies):
    """-> (new grid, n_new_cells): a copy of `grid` with the `bodies` rasterized in and the EDT recomputed.  `grid` is not modified."""
    mask = rasterize(grid, m, d, bodies)
    occ = grid.occ | mask
    edt = ndimage.distance_transform_edt(~occ) * grid.res
    return dataclasses.replace(grid, occ=occ, edt=edt), int((mask & ~grid.occ).sum())


def occupied_at(grid, x, y) -> bool:
    ix = int(math.floor((x - grid.x0) / grid.res))
    iy = int(math.floor((y - grid.y0) / grid.res))
    ny, nx = grid.occ.shape
    return bool(0 <= ix < nx and 0 <= iy < ny and grid.occ[iy, ix])
