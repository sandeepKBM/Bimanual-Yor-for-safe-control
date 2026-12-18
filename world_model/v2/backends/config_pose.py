"""backends/config_pose.py -- the robot of the MEASURED scene model (a GeomWorld's planning point) posed at a given configuration, and the clearances there.  SIMULATION ONLY.   (S2, 12-15)

    parse_config(config)                  -> dict(base=(x, y, yaw), lift, left=(7,), right=(7,), crate=(7,)|None)     the 18-vector of the failure record (or the HPP layouts)
    nominal_base(task)                    -> (x, y, yaw) of the base rotation centre in the unmoved scene (MODEL: base_geometry + SwerveBase yaw)
    posed_scene(gw, config=None, ...)     -> (m, d) the planning-point scene (NOT the truth world) with the base at config.base and the arms at config.left / right
    pair_distances(m, d, ...)             -> dict(world=[...], arm_arm=[...], crate=[...]) of (robot geom, other geom, distance) sorted, each a MODEL convex-hull GJK distance
    plan_steps(plan) / planned_bases(plan, start) -> the plan's steps as [{skill, args}] / dict(grasp=pose, travel=pose|None)
    route_poses(start, route)             -> [(x, y, yaw)] the base rotation centre after each segment of a plan's base_move route (MODEL: line along the heading, turn in place, ccw)

Config layouts accepted by parse_config (a record's `config`): a dict(base_x, ...) is not accepted, only vectors:
    18  [x, y, yaw, lift, left joint 1..7, right joint 1..7]                                 the contract layout of the failure record
    20  [x, y, cos yaw, sin yaw, lift_1, lift_2, left 1..7, right 1..7]                       the HPP robot layout (planners/hpp/server.py mapping)
    27  the HPP layout plus the crate pose [x y z qx qy qz qw] (the crate is moved to it; quaternion x, y, z, w as pinocchio)
The lift is NOT posed: the sim model of the robot has no lift joint (it is fixed at its start height, as in the HPP parts that lock lift_1 = lift_2).  The value is returned for the caller's text.

Frames: world frame; x, y, yaw = the base ROTATION CENTRE (the frame of base_sweep.start_pose).  The base is placed by the one spec edit scenes.contents.apply_base_pose
(offset from the nominal base about the base geometry centre), the same one the hold solver uses.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.backends.scenes import pan as PS

NO_LINK_DIST_M = 0.10      # MODEL: the distance cut-off of the pair search (clearance._DMAX); a pair farther than this is not listed
_NOMINAL = {}              # task -> (x, y, yaw)


def parse_config(config):
    """-> dict(base=(x, y, yaw), lift, left, right, crate) from an 18 / 20 / 27 vector (module doc).  ValueError for any other length or a non-finite entry."""
    v = np.asarray(config, float).ravel()
    if not np.all(np.isfinite(v)):
        raise ValueError("config: non-finite entry")
    if v.size == 18:
        return dict(base=(float(v[0]), float(v[1]), float(v[2])), lift=float(v[3]), left=v[4:11].copy(), right=v[11:18].copy(), crate=None)
    if v.size in (20, 27):
        return dict(base=(float(v[0]), float(v[1]), float(math.atan2(v[3], v[2]))), lift=float(v[4]), left=v[6:13].copy(), right=v[13:20].copy(),
                    crate=None if v.size == 20 else v[20:27].copy())
    raise ValueError(f"config: expected 18 (x, y, yaw, lift, 14 joints), 20 or 27 (HPP layout) entries, got {v.size}")


def route_poses(start, route):
    """[(x, y, yaw)] after each segment of `route` ([{"line": m} | {"turn": deg}, ...], the base_move route of a plan) from start = (x, y, yaw).  MODEL: a line moves the rotation centre
    along the current heading (negative = backwards), a turn adds to the yaw in place (counter-clockwise).  Unknown / malformed segments are skipped."""
    x, y, a = (float(t) for t in start)
    out = []
    for seg in route or []:
        if not isinstance(seg, dict):
            continue
        if isinstance(seg.get("line"), (int, float)):
            x, y = x + float(seg["line"]) * math.cos(a), y + float(seg["line"]) * math.sin(a)
        elif isinstance(seg.get("turn"), (int, float)):
            a += math.radians(float(seg["turn"]))
        else:
            continue
        out.append((x, y, a))
    return out


def _get(o, k, default=None):
    if o is None:
        return default
    if isinstance(o, dict):
        return o.get(k, default)
    if hasattr(o, "to_dict"):
        return o.to_dict().get(k, default)
    return getattr(o, k, default)


def plan_steps(plan):
    st = _get(plan, "steps", None) or []
    out = []
    for s in st:
        if isinstance(s, dict):
            out.append(dict(skill=s.get("skill"), args=s.get("args") or {}))
        else:
            c = getattr(s, "call", s)
            out.append(dict(skill=getattr(c, "skill", None), args=dict(getattr(c, "args", None) or {})))
    return out


def planned_bases(plan, start):
    """-> dict(grasp=(x, y, yaw), travel=(x, y, yaw) | None): the base poses of the plan from `start` (module doc, MODEL route integration).  grasp = after the base_move that has `arms` and comes before
    the grasp step (else the start pose); travel = after the carry base_move (the one without `arms`), None when the plan has none."""
    grasp, travel = tuple(start), None
    seen_grasp = False
    for s in plan_steps(plan):
        if s["skill"] == "grasp":
            seen_grasp = True
        if s["skill"] == "base_move":
            poses = route_poses(grasp if "arms" in s["args"] else (travel or grasp), s["args"].get("route"))
            if "arms" in s["args"] and not seen_grasp and poses:
                grasp = poses[-1]
            elif poses:
                travel = poses[-1]
    return dict(grasp=grasp, travel=travel)


class PointScene:
    """a sim world standing in for a GeomWorld where there is no measured set for the task yet (a test of the renders on box_shelf): `world` is used as the planning point as it is.
    It carries only what posed_scene / render_failure read: task, base_dpose, key()."""

    def __init__(self, task, world):
        self.task, self.world, self.base_dpose = task, world, (0.0, 0.0, 0.0)

    def key(self):
        import hashlib
        return hashlib.sha256(repr(self.world).encode()).hexdigest()[:20]


def _unmoved(gw):
    """the planning-point sim world of the set with the base at the scene's nominal pose (base_dpose = 0): the scene every posed model is built from."""
    if isinstance(gw, PointScene):
        return replace(gw.world, base_dpose=(0.0, 0.0, 0.0))
    from world_model.v2.backends import geom_world as GW
    return replace(GW.point_world(gw), base_dpose=(0.0, 0.0, 0.0))


def nominal_base(gw_or_task, world=None):
    """(x, y, yaw) of the base rotation centre of the unmoved scene.  MODEL: c = scenes.base_geometry()[0] (xy), yaw = SwerveBase._yaw0 of the compiled scene (as base_sweep.start_pose)."""
    from world_model.v2.robots.yor_base import swerve as SW
    task = gw_or_task if isinstance(gw_or_task, str) else gw_or_task.task
    if task not in _NOMINAL:
        w = world if world is not None else (_unmoved(gw_or_task) if not isinstance(gw_or_task, str) else None)
        if w is None:
            raise ValueError("nominal_base(task) needs a world")
        m = PS.apply_sim_defaults(BS.build_spec(w, **BS.build_kw(task)).compile())
        d = mujoco.MjData(m)
        yaw0 = float(SW.SwerveBase(m, d)._yaw0)
        c, _ = BS.base_geometry()
        _NOMINAL[task] = (float(c[0]), float(c[1]), yaw0)
    return _NOMINAL[task]


def posed_scene(gw, config=None, base=None, arms=None):
    """-> (m, d, info): the planning-point scene of `gw` (midpoint geometry of the SET, never the truth world), the base at `base` (x, y, yaw) (default config.base, else the nominal
    pose), the arms at `arms` ({"left": q7, "right": q7}; default config.left / right, else the model's default arm pose), the crate moved to config.crate when given.
    info = dict(base, lift, nominal_base)."""
    cfg = parse_config(config) if config is not None else None
    w = _unmoved(gw)
    nb = nominal_base(gw, w)
    b = tuple(base) if base is not None else (cfg["base"] if cfg is not None else nb)
    off = (float(b[0] - nb[0]), float(b[1] - nb[1]), math.degrees(float(b[2] - nb[2])))
    spec = BS.build_spec(w, **BS.build_kw(gw.task))
    if max(abs(t) for t in off) > 1e-12:
        SC.apply_base_pose(spec, off)
    m = PS.apply_sim_defaults(spec.compile())
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    q = arms if arms is not None else ({"left": cfg["left"], "right": cfg["right"]} if cfg is not None else None)
    if q is not None:
        for s in C.SIDES:
            for j in range(7):
                d.qpos[m.jnt_qposadr[m.joint(f"{s}_arm_joint{j + 1}").id]] = float(q[s][j])
    if cfg is not None and cfg["crate"] is not None:
        a = m.jnt_qposadr[m.joint("obj_free").id]
        c = cfg["crate"]
        d.qpos[a:a + 3] = c[:3]
        d.qpos[a + 3:a + 7] = [c[6], c[3], c[4], c[5]]                     # HPP / pinocchio quaternion order (x, y, z, w) -> MuJoCo (w, x, y, z)
    mujoco.mj_forward(m, d)
    return m, d, dict(base=tuple(float(t) for t in b), lift=None if cfg is None else cfg["lift"], nominal_base=nb)


def _geoms(m):
    """-> (robot geoms by side {"left": [], "right": [], "other": []}, world geoms, crate geoms), collidable ones; the floor is not a world geom (the wheels stand on it)."""
    base_root = int(m.body_rootid[m.body("base").id])
    obj_roots = {int(m.body_rootid[m.body(n).id]) for n in ("obj", "contents") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
    rob = {"left": [], "right": [], "other": []}
    wld, crt = [], []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        root, bn = int(m.body_rootid[m.geom_bodyid[g]]), m.body(m.geom_bodyid[g]).name
        if root == base_root:
            rob["left" if bn.startswith("left_arm") else "right" if bn.startswith("right_arm") else "other"].append(g)
        elif root in obj_roots:
            crt.append(g)
        elif m.geom_bodyid[g] == 0 and m.geom(g).name != "floor":
            wld.append(g)
    return rob, wld, crt


def geom_label(m, g):
    return m.geom(g).name or (m.body(m.geom_bodyid[g]).name + f"/geom{g}")


def pair_distances(m, d, dmax=NO_LINK_DIST_M, top=8):
    """clearances at the model's current state.  -> dict(world=[(robot link, scene part, dist m, robot geom id, other geom id)...], arm_arm=[...], crate=[...]); each list is sorted by distance,
    capped at `top`, only pairs closer than dmax.  MODEL: convex-hull GJK distance (robots/nero_arm/clearance._dist; negative = penetration depth).
    world: every collidable robot geom vs every static box of the scene (floor excluded).  arm_arm: left-arm geoms vs right-arm geoms.  crate: every robot geom vs the carried crate (a claw on its tab
    touches it by design: the caller decides what that means)."""
    from world_model.v2.backends import base_sweep as BSW
    rob, wld, crt = _geoms(m)
    allr = rob["left"] + rob["right"] + rob["other"]
    link = lambda g: m.body(m.geom_bodyid[g]).name

    def run(A, B):
        out = []
        for a in A:
            for b in B:
                dist = BSW._dist(m, d, a, b, dmax)
                if dist < dmax:
                    out.append((link(a), geom_label(m, b) if m.geom_bodyid[b] == 0 else link(b), float(dist), int(a), int(b)))
        return sorted(out, key=lambda t: t[2])[:top]

    return dict(world=run(allr, wld), arm_arm=run(rob["left"], rob["right"]), crate=run(allr, crt))
