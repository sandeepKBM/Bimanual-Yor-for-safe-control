"""teleop/reach_over.py -- which wall cells the NERO arms may reach OVER (task=pick).  SIMULATION ONLY.

Pick mode used to check the WALL rows against the chassis box only (shield.ShieldCfg.fp_wall), because the full footprint (arms, ~0.57 m forward) overlaps the furniture top the
robot docks at.  That left the arms unchecked against walls, doors and furniture that is higher than the arms.  Now the shield runs the wall rows twice:
  1. the chassis box against the whole shield grid (`sim.occ_ctrl`, unchanged);
  2. the ARM footprint against `ReachOver.grid(lift)` = the shield grid MINUS the cells whose highest static obstacle is below the arms.  The arm footprint is the boundary of the
     xy convex hull of each arm's collision geoms at the CURRENT joint state (`footprint_pts`, padded by LIVE_PAD).  It is not the fixed NERO_FP box (`sim.fp`): that box is the
     union envelope of both arms (it reaches 0.57 m forward and 0.27 m to +y) and at the h5 `worktop_w` stand-off it touches a house plant on the counter that the hand
     clears by 6 cm, so the shield would force the base off the stand-off.  The hull is exact for the arms (a superset of their xy shadow), the box is looser.

RULE (MODEL).  A cell is "reach-over" at the current lift iff  hz(cell) < Z_ARM_LOW + lift_actual,  where
  hz(cell)   = the highest z of any static collision geom whose xy convex hull covers the cell centre (the pick table / hand-off slabs included, props NOT: a prop stands on a
               surface whose own hull covers its cells, and reaching it is the pick, not a base collision);
  Z_ARM_LOW  = the lowest z of any arm collision geom whose xy hull leaves the chassis box (core.worlds.pick_placement.CHASSIS), read from the compiled model at the hold pose
               and lift 0 in `arm_z_low0`.  The lift raises the arm base rigidly, so z_low(lift) = Z_ARM_LOW + lift.
A cell that no hull covers is never cleared.  A convex hull over-covers a concave object (a chair back), so hz is an over-estimate there: the rule errs towards "obstacle".
What it admits: arms over a counter, desk, table, chest, floor plant ... that is lower than every arm part outside the chassis at the lift of the run.  What it leaves out:
(a) arms jogged BELOW the hold pose while the base drives (z_low is the hold-pose value, so the base is not stopped when the hands go down to a prop, but driving with the hands
deployed low is not checked); (b) things above the 1.15 m band of the grid (arms at lift reach above it; the grid does not know them); (c) the cells are static at build, like the grid.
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


class ReachOver:
    """`grid(lift)` -> the shield grid without the cells the arms pass over (cached per set of heights below the arm)."""

    def __init__(self, sim, scene_key=None):
        grid = sim.occ_ctrl
        self.base = grid
        m, d = sim.m, sim.d
        self.z0, self.z0_body = arm_z_low0(m, d, sim.pose(), sim.lift_actual())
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
        self._arms = []                                       # per arm: (geom index per point, local points): per-tick world points as geom.LiveFootprint
        for nm in ARM_ROOTS:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
            if bid < 0:
                continue
            sub = _subtree(m, bid)
            gs = [g for g in coll if int(m.geom_bodyid[g]) in sub]
            P = np.concatenate([GM._local_points(m, g) for g in gs])
            gi = np.concatenate([np.full(len(GM._local_points(m, g)), g, np.int32) for g in gs])
            self._arms.append((gi, P))
        self._levels = np.unique(hz[np.isfinite(hz) & grid.occ])       # heights of the occupied cells: the cleared set only changes when z_low crosses one
        self._cache = {}

    def footprint_pts(self, sim):
        """robot-frame points (n, 2) on the boundary of each arm's xy hull at the current joint state, padded by LIVE_PAD on every side."""
        d = sim.d
        pose = sim.pose()
        c, s = np.cos(pose[2]), np.sin(pose[2])
        pad = np.array([[LIVE_PAD, LIVE_PAD], [LIVE_PAD, -LIVE_PAD], [-LIVE_PAD, LIVE_PAD], [-LIVE_PAD, -LIVE_PAD]])
        out = []
        for gi, P in self._arms:
            R = d.geom_xmat[gi].reshape(-1, 3, 3)
            w = (np.einsum("nij,nj->ni", R, P) + d.geom_xpos[gi])[:, :2] - np.asarray(pose[:2])
            loc = np.stack([w[:, 0] * c + w[:, 1] * s, -w[:, 0] * s + w[:, 1] * c], 1)          # R(yaw)^T w
            pts = (loc[:, None, :] + pad[None]).reshape(-1, 2)                                   # square pad >= disc pad
            poly = pts[ConvexHull(pts).vertices]
            for a, b in zip(poly, np.roll(poly, -1, axis=0)):                                    # boundary samples, HULL_STEP apart
                n = max(int(np.ceil(np.linalg.norm(b - a) / HULL_STEP)), 1)
                out.append(a + (b - a) * (np.arange(n) / n)[:, None])
        return np.concatenate(out)

    def _key(self, lift):
        return int(np.searchsorted(self._levels, self.z0 + float(lift), side="left"))

    def grid(self, lift):
        k = self._key(lift)
        g = self._cache.get(k)
        if g is None:
            occ = self.base.occ & ~(self.hz < self.z0 + float(lift))
            edt = ndimage.distance_transform_edt(~occ) * self.base.res
            g = dataclasses.replace(self.base, occ=occ, edt=edt)
            self._cache[k] = g
        return g
