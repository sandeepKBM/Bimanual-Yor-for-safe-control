"""teleop/reach_over.py -- which wall cells the NERO arms may reach OVER (task=pick).  SIMULATION ONLY.

Pick mode used to check the WALL rows against the chassis box only (shield.ShieldCfg.fp_wall), because the full footprint (arms, ~0.57 m forward) overlaps the furniture top the
robot docks at.  That left the arms unchecked against walls, doors and furniture that is higher than the arms.  Now the shield runs the wall rows twice:
  1. the chassis box against the whole shield grid (`sim.occ_ctrl`, unchanged);
  2. the ARM footprint against `ReachOver.grid_z(z_low)` = the shield grid MINUS the cells whose highest static obstacle is below that arm's live lowest point.  The arm footprint is the boundary of the
     xy convex hull of each arm's collision geoms at the CURRENT joint state (`footprint_pts`, padded by LIVE_PAD).  It is not the fixed NERO_FP box (`sim.fp`): that box is the
     union envelope of both arms (it reaches 0.57 m forward and 0.27 m to +y) and at the h5 `worktop_w` stand-off it touches a house plant on the counter that the hand
     clears by 6 cm, so the shield would force the base off the stand-off.  The hull is exact for the arms (a superset of their xy shadow), the box is looser.

RULE (MODEL).  Per arm k, at the current tick, with
  Z_k        = the LIVE lowest z of the collision geoms of arm k whose xy hull leaves the chassis box (core.worlds.pick_placement.CHASSIS): `ArmLive.z_low`, read from the
               current joint state and lift (the lift is in the geom positions), so jogging the arm down lowers it at once;
  hz(cell)   = the highest z of any static collision geom whose xy convex hull covers the cell centre (the pick table / hand-off slabs included, props NOT: a
               prop stands on a surface whose own hull covers its cells, and reaching it is the pick, not a base collision);
  a cell is "reach-over" for arm k iff  hz(cell) < Z_k.   O_k = occupied cells of the grid that are not reach-over for arm k.  (An occupied cell whose hz is unknown (-inf) is never reach-over; at h5 there is none: every
  occupied cell is under a stamped geom, props stand on stamped surfaces.)  z is rounded down to Z_QUANT before the lookup.
Everything of arm k outside the chassis box is at or above Z_k > hz(cell) over a reach-over cell, so it cannot touch that cell (the inside of the chassis box is the chassis pass).
The shield checks, for each arm k against O_k (grid_z(Z_k)):
  (a) the boundary of the padded hull H_k against O_k with the usual wall CBF rows (stop at d_wall, push out when inside the buffer) for the hull points that are NOT inside O_k;
  (b) `overlap`: every cell of O_k that H_k already covers (the arm is over / inside furniture it is below the top of, e.g. the base docked at a counter while the hands are down for
      a grasp) gets a NO-DEEPER row  e . v_q >= 0  (b = 0, no push), e = unit vector from the cell to the nearest FREE cell of O_k.  So while the overlap exists the base may stop or move
      so that no covered cell gets deeper; it is never pushed (a push off the dock during a grasp) and never moved deeper.
Guarantee type: sampled, first order (hull boundary samples at HULL_STEP, one row per covered cell centre; the no-deeper rows hold the depth non-increasing because depth = min over free cells f of |q - f| <= |q(t+dt) - f| for the nearest f; the rows are exact for the cone they span, `shield._cone_vertices`).
What it leaves out: (a) things above the 1.15 m band of the grid (arms at lift reach above it; the grid does not know them); (b) the cells are static at build, like the grid;
(c) Z_k is one number per arm: a hand lowered beside a counter makes the counter obstacle for the whole hull of that arm (conservative); (d) vertical motion inside one tick (jog
<= jog_v_max, lift <= lift_v_max): a cell cleared at tick t may stop being cleared at t+1, and then the overlap rows stop the base.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import mujoco
from scipy import ndimage
from scipy.spatial import ConvexHull

from world_model.v2.backends.house.pick import placement as PL
from world_model.v2.backends.house.teleop import geom as GM
from world_model.v2.backends.house.teleop import occ_extra as OX
from world_model.v2.core.worlds import pick_placement as PD

LIVE_PAD = 0.02              # m, as shield.ShieldCfg.live_pad: covers the <= 5 ms kinematics lag + tracking error (a MODEL allowance already used by the live footprint)
HULL_STEP = 0.05             # m, boundary sample spacing (as the shield's fixed footprint)
Z_QUANT = 0.005              # m, the arm's live z is rounded DOWN to this step before the grid lookup (conservative; bounds the number of EDT recomputations while an arm or the lift moves)
ARM_ROOTS = ("left_arm_link0", "right_arm_link0")
_STATIC_CACHE = {}                                           # (scene name, grid shape, x0, y0) -> hz of the static house (the scene is static between episodes)


def _subtree(m, root):
    out = {root}
    for b in range(root + 1, m.nbody):                       # MJCF bodies are ordered parent-before-child
        if int(m.body_parentid[b]) in out:
            out.add(b)
    return out


def _robot_bodies(m):
    """ids of every body in the subtree of a mocap body (the robot base and everything riding on it)."""
    out = set()
    for b in range(m.nbody):
        if int(m.body_mocapid[b]) >= 0 or int(m.body_parentid[b]) in out:
            out.add(b)
    return out


def _geom_pts_world(m, d, g):
    R = d.geom_xmat[g].reshape(3, 3)
    return GM._local_points(m, g) @ R.T + d.geom_xpos[g]


def arm_z_low0(m, d, pose, lift, chassis=PD.CHASSIS):
    """Z_ARM_LOW [m]: lowest z, at lift 0, of the arm collision geoms whose xy hull leaves the chassis box (robot frame of `pose`).  -> (z, name of the body)."""
    R = GM.rot(pose[2])
    bodies = set()
    for nm in ARM_ROOTS:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        if bid >= 0:
            bodies |= _subtree(m, bid)
    best, who = np.inf, None
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in bodies or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        p = _geom_pts_world(m, d, g)
        loc = (p[:, :2] - np.asarray(pose[:2])) @ R                      # robot-frame xy
        outside = (loc[:, 0] < chassis["x"][0]) | (loc[:, 0] > chassis["x"][1]) | (loc[:, 1] < chassis["y"][0]) | (loc[:, 1] > chassis["y"][1])
        if outside.any() and p[:, 2].min() < best:
            best, who = float(p[:, 2].min()), m.body(int(m.geom_bodyid[g])).name
    if who is None:
        raise ValueError("no arm geom outside the chassis box: the reach-over rule has no arm to bound")
    return best - float(lift), who


def _stamp_heights(hz, grid, m, d, geoms):
    """hz[cell] = max(hz[cell], top z of the geom) over the cells whose centre is in the geom's xy hull (geoms in the grid's z band only)."""
    for g in geoms:
        lo, hi = PL.geom_aabb_world(m, d, g)
        if hi[2] <= OX.Z_BASE or lo[2] >= OX.ROBOT_TOP:
            continue
        p = _geom_pts_world(m, d, g)
        if p[:, 2].max() <= OX.Z_BASE or p[:, 2].min() >= OX.ROBOT_TOP:
            continue
        xy = p[:, :2]
        try:
            poly = xy[ConvexHull(xy).vertices]
        except Exception:                                    # degenerate (a vertical sliver): its xy bounding box
            a, b = xy.min(0), xy.max(0)
            poly = np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])
        cells = np.zeros(hz.shape, bool)
        OX._fill(poly, grid, cells)
        hz[cells] = np.maximum(hz[cells], float(p[:, 2].max()))


@dataclasses.dataclass
class ArmLive:
    """one arm at the current tick (robot frame of `sim.pose()`): the padded xy hull (counter-clockwise vertices), samples of its boundary, and the live low point."""
    name: str
    poly: np.ndarray
    pts: np.ndarray
    z_low: float


class ReachOver:
    """`arms(sim)` -> [ArmLive]; `grid_z(z)` -> the shield grid without the cells lower than z (cached per Z_QUANT step of z); `overlap(arm, grid, pose)` -> the no-deeper rows' data."""

    MAX_WINDOW_M = 1.0           # m, margin of the local EDT window of `overlap` (the nearest free cell is searched inside it; the global EDT is the fallback)

    def __init__(self, sim, scene_key=None, chassis=PD.CHASSIS):
        grid = sim.occ_ctrl
        self.base = grid
        self.chassis = chassis
        m, d = sim.m, sim.d
        self.z0, self.z0_body = arm_z_low0(m, d, sim.pose(), sim.lift_actual(), chassis)
        key = (scene_key or getattr(sim.scene, "name", None), grid.occ.shape, grid.x0, grid.y0)
        hz = _STATIC_CACHE.get(key)
        skip = _robot_bodies(m)
        names = {b: (m.body(b).name or "") for b in range(m.nbody)}
        dyn = ("pp_", "pickt", "tp_")                        # props (not stamped), the pick table and the hand-off slabs (stamped per build: they depend on the run)
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])]
        if hz is None:
            hz = np.full(grid.occ.shape, -np.inf)
            _stamp_heights(hz, grid, m, d, [g for g in coll if int(m.geom_bodyid[g]) not in skip and int(m.body_weldid[m.geom_bodyid[g]]) == 0
                                            and not names[int(m.geom_bodyid[g])].startswith(dyn)])
            _STATIC_CACHE[key] = hz
        hz = hz.copy()
        _stamp_heights(hz, grid, m, d, [g for g in coll if names[int(m.geom_bodyid[g])].startswith(("pickt", "tp_"))])
        self.hz = hz
        self._arms = []                                       # per arm: (name, geom index per point, local points, start of each geom's points): per-tick world points as geom.LiveFootprint
        for nm in ARM_ROOTS:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
            if bid < 0:
                continue
            sub = _subtree(m, bid)
            gs = [g for g in coll if int(m.geom_bodyid[g]) in sub]
            loc = [GM._local_points(m, g) for g in gs]
            P = np.concatenate(loc)
            gi = np.concatenate([np.full(len(l), g, np.int32) for g, l in zip(gs, loc)])
            starts = np.concatenate([[0], np.cumsum([len(l) for l in loc])[:-1]]).astype(int)
            self._arms.append((nm, gi, P, starts))
        self._cache = {}
        self._free_cache = {}

    def arms(self, sim):
        """-> [ArmLive] at the current joint state and lift: padded xy hull (LIVE_PAD on every side) in the robot frame, its boundary samples (HULL_STEP apart) and the live lowest z of the
        arm geoms that leave the chassis box (inf when the arm is inside it)."""
        d = sim.d
        pose = sim.pose()
        c, s = np.cos(pose[2]), np.sin(pose[2])
        pad = np.array([[LIVE_PAD, LIVE_PAD], [LIVE_PAD, -LIVE_PAD], [-LIVE_PAD, LIVE_PAD], [-LIVE_PAD, -LIVE_PAD]])
        ch = self.chassis
        out = []
        for nm, gi, P, starts in self._arms:
            R = d.geom_xmat[gi].reshape(-1, 3, 3)
            wp = np.einsum("nij,nj->ni", R, P) + d.geom_xpos[gi]
            w = wp[:, :2] - np.asarray(pose[:2])
            loc = np.stack([w[:, 0] * c + w[:, 1] * s, -w[:, 0] * s + w[:, 1] * c], 1)          # R(yaw)^T w
            outside = (loc[:, 0] < ch["x"][0]) | (loc[:, 0] > ch["x"][1]) | (loc[:, 1] < ch["y"][0]) | (loc[:, 1] > ch["y"][1])
            leaves = np.logical_or.reduceat(outside, starts)                                     # per geom: any point outside the chassis box
            zmin = np.minimum.reduceat(wp[:, 2], starts)
            z_low = float(zmin[leaves].min()) if leaves.any() else np.inf
            core = loc[ConvexHull(loc).vertices]                                                 # hull(hull(A) + square) = hull(A + square): pad the few vertices only
            pts = (core[:, None, :] + pad[None]).reshape(-1, 2)                                  # square pad >= disc pad
            poly = pts[ConvexHull(pts).vertices]                                                 # counter-clockwise
            bnd = []
            for a, b in zip(poly, np.roll(poly, -1, axis=0)):                                    # boundary samples, HULL_STEP apart
                n = max(int(np.ceil(np.linalg.norm(b - a) / HULL_STEP)), 1)
                bnd.append(a + (b - a) * (np.arange(n) / n)[:, None])
            out.append(ArmLive(nm, poly, np.concatenate(bnd), z_low))
        return out

    def footprint_pts(self, sim):
        """robot-frame points (n, 2) on the boundary of each arm's padded xy hull at the current joint state (all arms)."""
        return np.concatenate([a.pts for a in self.arms(sim)])

    def grid_z(self, z):
        """the shield grid without the cells that are reach-over for an arm whose lowest outside-chassis point is at height z: hz < z.  z is rounded DOWN to a multiple of Z_QUANT
        (a lower z clears fewer cells, so this errs towards "obstacle"); one EDT per step of Z_QUANT the arm moves.  A cell whose height is unknown (-inf: no stamped geom covers it) is never cleared."""
        k = int(np.floor(float(z) / Z_QUANT)) if np.isfinite(z) else 10 ** 6
        g = self._cache.get(k)
        if g is None:
            zq = k * Z_QUANT
            occ = self.base.occ & ~(np.isfinite(self.hz) & (self.hz < zq))
            edt = ndimage.distance_transform_edt(~occ) * self.base.res
            g = dataclasses.replace(self.base, occ=occ, edt=edt)
            self._cache[k] = g
        return g

    def grid(self, lift):
        """the grid for an arm at the HOLD pose raised by `lift` (z = Z_ARM_LOW + lift); the shield uses `grid_z(arm.z_low)` of the live arm."""
        return self.grid_z(self.z0 + float(lift))

    def _free_index(self, grid):
        """nearest-free-cell index of the whole grid (fallback of `overlap`), cached per grid."""
        k = id(grid)
        v = self._free_cache.get(k)
        if v is None:
            _, ind = ndimage.distance_transform_edt(grid.occ, return_indices=True)
            v = (grid, ind)                                   # keep the grid alive so id() stays unique
            self._free_cache[k] = v
        return v[1]

    def overlap(self, arm, grid, pose):
        """the cells of `grid` (occupied for this arm) that the arm's padded hull covers (cell centre within half a cell diagonal of the hull, so every cell a boundary sample falls in is
        included), as rows of the no-deeper condition.  -> (q, e): q = cell centres and e = unit vectors from each cell to the nearest FREE cell, both in the robot frame of `pose`; (0, 2) arrays when none."""
        res = grid.res
        c, s = np.cos(pose[2]), np.sin(pose[2])
        Rm = np.array([[c, -s], [s, c]])
        wv = arm.poly @ Rm.T + np.asarray(pose[:2])
        ny, nx = grid.occ.shape
        w = 0.7072 * res
        ix0, ix1 = max(int(np.floor((wv[:, 0].min() - w - grid.x0) / res)), 0), min(int(np.ceil((wv[:, 0].max() + w - grid.x0) / res)), nx - 1)
        iy0, iy1 = max(int(np.floor((wv[:, 1].min() - w - grid.y0) / res)), 0), min(int(np.ceil((wv[:, 1].max() + w - grid.y0) / res)), ny - 1)
        empty = (np.zeros((0, 2)), np.zeros((0, 2)))
        if ix1 < ix0 or iy1 < iy0:
            return empty
        sub = grid.occ[iy0:iy1 + 1, ix0:ix1 + 1]
        cy, cx = np.nonzero(sub)
        if not len(cy):
            return empty
        iy, ix = cy + iy0, cx + ix0
        cw = np.stack([grid.x0 + (ix + 0.5) * res, grid.y0 + (iy + 0.5) * res], 1)
        ql = (cw - np.asarray(pose[:2])) @ Rm                                      # R^T (p - pos), robot frame
        inside = np.ones(len(ql), bool)
        for a, b in zip(arm.poly, np.roll(arm.poly, -1, axis=0)):                  # convex, counter-clockwise: left of every edge
            e = b - a
            inside &= (e[0] * (ql[:, 1] - a[1]) - e[1] * (ql[:, 0] - a[0])) / (np.hypot(*e) + 1e-12) >= -w
        if not inside.any():
            return empty
        ix, iy, ql = ix[inside], iy[inside], ql[inside]
        # nearest free cell: EDT of the occupancy inside a window around the hull cells; valid where the found distance fits inside the window (so the true nearest cell is inside it)
        pad = int(np.ceil(self.MAX_WINDOW_M / res))
        wx0, wx1 = max(ix.min() - pad, 0), min(ix.max() + pad + 1, nx)
        wy0, wy1 = max(iy.min() - pad, 0), min(iy.max() + pad + 1, ny)
        win = grid.occ[wy0:wy1, wx0:wx1]
        dist, ind = ndimage.distance_transform_edt(win, return_indices=True)
        ly, lx = iy - wy0, ix - wx0
        fy, fx = ind[0][ly, lx] + wy0, ind[1][ly, lx] + wx0
        edge = np.minimum.reduce([lx, win.shape[1] - 1 - lx, ly, win.shape[0] - 1 - ly])
        ok = (dist[ly, lx] <= edge) & (~win[ind[0][ly, lx], ind[1][ly, lx]])
        if not ok.all():
            gind = self._free_index(grid)
            fy = np.where(ok, fy, gind[0][iy, ix])
            fx = np.where(ok, fx, gind[1][iy, ix])
        v = np.stack([(fx - ix).astype(float), (fy - iy).astype(float)], 1)         # world frame (cells), x then y
        nrm = np.hypot(v[:, 0], v[:, 1])
        good = nrm > 0
        v = v[good] / nrm[good, None]
        return ql[good], v @ Rm                                                    # e in the robot frame: R^T v
