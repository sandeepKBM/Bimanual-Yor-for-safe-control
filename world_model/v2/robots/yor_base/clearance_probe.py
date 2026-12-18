"""robots/yor_base/clearance_probe.py -- the distance of the driving robot to the scene it BELIEVES, and the lever RHO_MAX of the tube rows (STELA-style, USER 2026-12-15).  SIMULATION ONLY.

Design (USER ruling 2026-12-15, relayed): the run-time obstacle problem is a PLANNING problem.  The planner derives, from the planned trajectory, a tube radius r(s) along every base-drive part
(planners/hpp_plan: r = d_plan - CLEARANCE_MIN - e_arm); the base MPC holds the base inside that tube (controllers/base_mpc, soft rows) and the driver stops on a tube exit.  This module supplies:
  Believed / believed_from_model   the scene the ROBOT BELIEVES (the measured set model the plan was made on: backends/geom_world compose / grown episode), as convex hull vertex sets in the world frame, NEVER the
                                   MuJoCo truth scene
  ClearanceProbe.min_clearance     the second, independent stop: the exact hull distance (Gilbert, robots/nero_arm/gjk_numba via clearance._gjk) of the robot (base, torso, wheels, both arms with claws,
                                   the welded load) to the Believed scene, recomputed every QUERY_EVERY steps (20 Hz); before the grasp the believed crate is an obstacle; mugs / contents are not rows
  rho_max_over_part                MODEL: the largest planar distance from the module-pivot centre to any robot / load point over a part (Lipschitz lever of the tube rows)
Bounds: QUERY_EVERY, C_STOP_M, STOP_SLACK_STEPS, ARM_SWEEP_SAMPLES are ASSUMED (below).
"""
from __future__ import annotations

import math

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import clearance as CL

CLEARANCE_MIN = CL.CLEARANCE_MIN   # ASSUMED 5 mm (robots/nero_arm/clearance.py): the planner's clearance, one source
QUERY_EVERY = 10                   # ASSUMED steps (= 0.05 s = 20 Hz at DT 5 ms): the believed-clearance query is recomputed this often
C_STOP_M = 0.002                   # ASSUMED m (coordinator 12-15): believed clearance below this stops the episode (base_clearance_low)
STOP_SLACK_STEPS = 20              # ASSUMED steps (= 0.1 s): tube-row slack > 0 for this many consecutive steps stops the episode (base_tube_exit)
ARM_SWEEP_SAMPLES = 24             # ASSUMED: knots of a part at which the arm configuration is posed to bound RHO_MAX
_DT = 0.005                        # s: control step (= carry.DT)
_EPS = 0.10                        # m: hull pairs farther apart than this are not evaluated (the distance is then reported as _EPS)


class Believed:
    """the believed scene: static obstacles (always) and movable ones (the crate: obstacles only while the load is not welded) as world-frame hull vertex sets."""

    def __init__(self):
        self.names, self.pts, self.ctr, self.rad, self.movable = [], [], [], [], []

    def add(self, name, pts, movable=False):
        P = np.asarray(pts, float).reshape(-1, 3)
        c = P.mean(0)
        self.names.append(str(name))
        self.pts.append(P)
        self.ctr.append(c)
        self.rad.append(float(np.linalg.norm(P - c, axis=1).max()))
        self.movable.append(bool(movable))

    def __len__(self):
        return len(self.names)

    def add_box(self, name, centre, half, yaw=0.0, movable=False):
        """an oriented box (yaw about +z): centre (3,), half sizes (3,)."""
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * np.asarray(half, float)
        self.add(name, corners @ R.T + np.asarray(centre, float), movable)


def geom_world_pts(m, d, g):
    """world-frame hull vertices of geom g (clearance._hull_pts)."""
    P, _ = CL._hull_pts(m, g)
    return P @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def _skip_body(m, b):
    return (m.body(b).name or "").startswith(("cup", "contents"))      # mugs / contents ride inside the load: not rows (coordinator 12-15)


def believed_from_model(m, d):
    """the believed scene of a believed-world model (m, d) = e.g. backends/geom_world._episode(gw).m / .d (the grown set scene the plan was made on): every collidable static geom (selected by body 0, not
    the floor / a plane) is a static obstacle; every collidable geom of a free body other than the robot's (not a mug / contents) is a movable one.  Geom types without a hull raise NotImplementedError."""
    B = Believed()
    base_root = int(m.body_rootid[m.body("base").id])
    free_roots = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE} - {base_root}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] | m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or m.geom(g).name == "floor":
            continue
        b = int(m.geom_bodyid[g])
        nm = m.geom(g).name or (m.body(b).name + "/geom")
        if b == 0:
            B.add(nm, geom_world_pts(m, d, g))
        elif int(m.body_rootid[b]) in free_roots and not _skip_body(m, b):
            B.add(nm, geom_world_pts(m, d, g), movable=True)
    return B


def hull_distance(Wa, Wb):
    """exact distance between two convex hulls (vertex sets); an overlap gives -(penetration depth) as clearance._dist."""
    dist = CL._gjk(Wa, Wb)
    if dist > 2e-5:
        return float(dist)
    from scipy.spatial import ConvexHull
    try:
        D = (Wa[:, None, :] - Wb[None, :, :]).reshape(-1, 3)
        return -float(np.min(-ConvexHull(D).equations[:, 3]))
    except Exception:
        return 0.0


class ClearanceProbe:
    """the believed-scene clearance of the robot (+ the welded load) at the measured state of (m, d).
    robot_g / load_g: geom ids (robot = every collidable geom under the base's root; load = the carried bodies', no mugs / contents); load_active(): True while the load is welded."""

    def __init__(self, m, d, believed: Believed, robot_g, load_g=(), load_active=None):
        self.m, self.d, self.B = m, d, believed
        self.robot_g, self.load_g = list(robot_g), list(load_g)
        self.load_active = load_active if load_active is not None else (lambda: False)
        self._rad = {g: float(CL._hull_pts(m, g)[1]) for g in self.robot_g + self.load_g}
        self._cache = None
        self.n_query = 0
        self.query_every = QUERY_EVERY       # steps between queries; start_track sets it from the plan (query_period)

    @classmethod
    def for_episode(cls, ep, believed):
        """ClearanceProbe of a CarryEpisode: robot = every collidable geom under the base's root, load = the geoms of ep.carried bodies and their descendants (not mugs / contents)."""
        m = ep.m
        root = int(m.body_rootid[m.body("base").id])
        valid = lambda g: bool(m.geom_contype[g] | m.geom_conaffinity[g])
        carried = set(int(b) for b in ep.carried)
        robot_g = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == root and valid(g)]

        def is_load(b):
            while b != 0:
                if b in carried:
                    return True
                b = int(m.body_parentid[b])
            return False
        load_g = [g for g in range(m.ngeom) if valid(g) and is_load(int(m.geom_bodyid[g])) and not _skip_body(m, int(m.geom_bodyid[g]))]
        return cls(m, ep.d, believed, robot_g, load_g, load_active=lambda: bool(getattr(ep, "grasped", False)))

    def min_clearance(self, force=False):
        """-> (d_min, (robot geom, obstacle) | None): the smallest hull distance to the believed scene now (capped at 0.10 m); cached on the sim time for QUERY_EVERY steps (dropped when the time goes backwards
        or the load state changes)."""
        d, t = self.d, float(self.d.time)
        active = bool(self.load_active())
        c = self._cache
        if not force and c is not None and c["active"] == active and 0.0 <= t - c["t"] < self.query_every * _DT - 1e-9:
            return c["d_min"], c["worst"]
        self.n_query += 1
        d_min, worst = _EPS, None
        for nm, Wb, cb, rb, mov in zip(self.B.names, self.B.pts, self.B.ctr, self.B.rad, self.B.movable):
            if mov and active:
                continue                                              # the crate rides with the robot now
            for g in self.robot_g + (self.load_g if active else []):
                if np.linalg.norm(d.geom_xpos[g] - cb) > self._rad[g] + rb + _EPS:      # each hull lies within its radius of its geom origin / centroid: exact lower bound on the distance
                    continue
                v = hull_distance(geom_world_pts(self.m, d, g), Wb)
                if v < d_min:
                    d_min, worst = float(v), (self.m.geom(g).name or (self.m.body(self.m.geom_bodyid[g]).name + "/geom"), nm)
        self._cache = dict(t=t, active=active, d_min=d_min, worst=worst)
        return d_min, worst


def query_period(v_point_max, clearance_min=CLEARANCE_MIN):
    """steps between believed-clearance queries so that no robot point travels farther between two queries than CLEARANCE_MIN - C_STOP_M (MODEL): v_point_max [m/s] = max over the timed plan of |v_xy| + RHO |w| (the
    fastest robot point of the base drive; arm motion is not in it: the arms move at <= 1 rad/s x the arm lever, checked in hpp_plan's chord bound, not here).  1 step at the fastest; QUERY_EVERY at most."""
    if v_point_max is None or not np.isfinite(v_point_max) or v_point_max <= 0.0:
        return QUERY_EVERY
    return int(max(1, min(QUERY_EVERY, math.floor((clearance_min - C_STOP_M) / (float(v_point_max) * _DT)))))


def weld_place(m, d, ep, load_bodies):
    """place the load bodies of a SCRATCH MjData `d` by the weld's relative pose (the load is a free body: mj_kinematics does not move it with the posed arms, the weld is only a soft constraint of the stepping
    sim).  The first ACTIVE weld of the episode (m.eq_data of weld_<side>: the pose of body 2 = the object in body 1's frame, set by episode_weld.set_weld at the weld-on) gives the object's pose from the posed
    claw body; every other free load body keeps its pose relative to the object.  Returns True when a weld was applied.  d is changed (qpos of the load joints, then mj_kinematics)."""
    act = [i for i in ep.weld_id.values() if ep.d.eq_active[i]]                  # the LIVE episode's weld state (a scratch MjData starts from the model's default activation)
    if not act:
        return False
    i = act[0]
    b1, b2 = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
    pos0, quat0 = d.xpos[b2].copy(), d.xquat[b2].copy()                    # the object / other load bodies BEFORE the move (relative poses)
    others = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and int(m.jnt_bodyid[j]) in load_bodies and int(m.jnt_bodyid[j]) != b2:
            b = int(m.jnt_bodyid[j])
            rel_p, rq = np.zeros(3), np.zeros(4)
            qi = np.zeros(4)
            mujoco.mju_negQuat(qi, quat0)
            mujoco.mju_rotVecQuat(rel_p, d.xpos[b] - pos0, qi)
            mujoco.mju_mulQuat(rq, qi, d.xquat[b])
            others.append((j, rel_p, rq))
    rel = m.eq_data[i, 3:6].copy()
    q_rel = m.eq_data[i, 6:10].copy()
    P1, Q1 = d.xpos[b1].copy(), d.xquat[b1].copy()
    wp, wq = np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(wp, rel, Q1)
    mujoco.mju_mulQuat(wq, Q1, q_rel)
    new_p, new_q = P1 + wp, wq
    jo = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and int(m.jnt_bodyid[j]) == b2]
    if not jo:
        return False
    a = m.jnt_qposadr[jo[0]]
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = new_p, new_q
    for j, rel_p, rq in others:
        a = m.jnt_qposadr[j]
        wp2, wq2 = np.zeros(3), np.zeros(4)
        mujoco.mju_rotVecQuat(wp2, rel_p, new_q)
        mujoco.mju_mulQuat(wq2, new_q, rq)
        d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = new_p + wp2, wq2
    mujoco.mj_kinematics(m, d)
    return True


def rho_max(m, d, geoms, pivot_xy):
    """MODEL [m]: the largest planar distance from the module-pivot centre `pivot_xy` to any hull vertex of `geoms` at the posed (m, d)."""
    best = 0.0
    for g in geoms:
        W = geom_world_pts(m, d, g)
        best = max(best, float(np.hypot(W[:, 0] - pivot_xy[0], W[:, 1] - pivot_xy[1]).max()))
    return best


def rho_max_over_part(ep, refs, load_g=()):
    """MODEL [m]: RHO_MAX of a base-drive part = the largest pivot-to-point distance over the robot (every collidable geom under the base's root) and the welded load (`load_g`, () before the grasp), with the arms
    posed at ARM_SWEEP_SAMPLES knots of the part's own joint references (refs["left"], refs["right"]) and the base at the CURRENT pose (the lever is relative to the pivot, so the base pose does not matter).  Uses a
    scratch MjData: the episode is not touched.  The load is placed on the posed claws by the weld's relative pose (weld_place; review 12-15 #8)."""
    m = ep.m
    root = int(m.body_rootid[m.body("base").id])
    valid = lambda g: bool(m.geom_contype[g] | m.geom_conaffinity[g])
    robot_g = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == root and valid(g)]
    scratch = mujoco.MjData(m)
    scratch.qpos[:], scratch.qvel[:] = ep.d.qpos, 0.0
    piv = np.asarray(ep.sb.pose(), float)[:2]
    n = len(refs["left"]) if refs.get("left") is not None else 0
    ks = np.unique(np.linspace(0, max(n - 1, 0), ARM_SWEEP_SAMPLES).astype(int)) if n else [0]
    best = 0.0
    for k in ks:
        for s in ("left", "right"):
            if n:
                scratch.qpos[ep.addr[s]] = np.asarray(refs[s][k], float)
        mujoco.mj_kinematics(m, scratch)
        if load_g:
            weld_place(m, scratch, ep, set(int(m.geom_bodyid[g]) for g in load_g) | set(int(b) for b in getattr(ep, "carried", ())))      # the load rides on the posed claws (weld), not at its old place
        best = max(best, rho_max(m, scratch, robot_g + list(load_g), piv))
    return best
