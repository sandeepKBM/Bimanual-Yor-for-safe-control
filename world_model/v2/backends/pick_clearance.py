"""backends/pick_clearance.py -- the physics behind the pick planner's clearance rows: min signed distance [m] of the arm + hand geoms of one or two NERO arms vs every other
collidable geom of a scene snapshot.  SIMULATION ONLY, no stepping.

  PickClearance(m, data, arms, target_name, target_box)      one object per plan_pick call; `data` is only READ (qpos copied into a private MjData)
  .measure(qs, target="all" | "no_fingers", target_shift=None, target_vs_static=False)  -> (min distance [m], (geom a, geom b))

Distance = exact distance between the convex hulls of two geoms (robots.nero_arm.clearance._hull_pts + the Numba GJK; negative = penetration depth).  mj_geomDistance is NOT used
(it returned 0.0 for separated mesh / box pairs in this repo, clearance.py).  A plane geom is a floor: distance = lowest hull point - plane z.
Pairs checked (arm = the geoms of the bodies left_arm_* / right_arm_*, moving = the arms named in `arms`):
  moving geom vs every static collidable geom (table, obstacles, the base / lift bodies, the idle arm), except
    * body pairs in the model's <contact><exclude> list and parent-child body pairs (the model's own filters);
  moving geom vs a geom of the SAME arm: every pair of bodies that are not the same body and not parent-child (MuJoCo excludes these pairs from contact, the planner does not;
    STRUCTURAL_SAME_ARM lists the pairs the model keeps closer than the clearance at every sampled configuration; the two jaws of one hand are exempt from each other);
    * the geoms of the TARGET object (named body / geom in the model, or the geoms inside the analytic target box), which are replaced by the analytic target box;
  moving geom vs the other moving arm;
  moving geom vs the analytic target box: every geom (target="all") or every geom except the gripper jaws (target="no_fingers": the jaws may touch the object at the grasp);
  target_vs_static=True (the lift): the target box, shifted by target_shift, vs every static geom except its SUPPORTS (static geoms within support_tol_m of the box at the start pose).
Supported geom types: box, mesh, cylinder (clearance._hull_pts), sphere and capsule (circumscribed polytope, MODEL: vertices on the sphere of radius r / cos(0.15 rad));
any other type raises (an obstacle is never silently skipped).
"""
from __future__ import annotations

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.robots.nero_arm import gripper as G
from world_model.v2.robots.nero_arm import nyu_gripper as NG

CLEARANCE_MIN = CL.CLEARANCE_MIN     # ASSUMED 5 mm (robots/nero_arm/clearance.py); re-exported so planners/ reads it through backends/

PEN_TOL_M = 1e-6         # numerical: a jaw-vs-object distance above -PEN_TOL_M is "touching, not penetrating" (hull distances of exactly touching boxes carry ~1e-15 noise; GJK threshold 2e-5)
DMAX_M = 0.10            # MODEL: distances above this are reported as DMAX_M (clearance._DMAX)
_POLY_R_FACTOR = 1.0 / np.cos(0.15)   # MODEL: icosphere (3 subdivisions, max vertex-to-facet angle < 0.15 rad) circumscribed


# MEASURED (600 uniform in-limit configurations of the right arm, seed 1, hull distance): link5-link7 separation max 1.07 mm, flange-link5 and flange-link6 always touching or
# overlapping (max 0.0 mm).  These wrist hulls overlap by construction, so no configuration can show CLEARANCE_MIN between them; every other non-adjacent pair is checked.
STRUCTURAL_SAME_ARM = frozenset({("link5", "link7"), ("flange", "link5"), ("flange", "link6")})   # body names without the "<side>_arm_" prefix

_NUT_CACHE = {}


def _theta_to_nut(th):
    """nut position [m] that goes with jaw hinge angle th (nyu_gripper.THETA_POLY inverse), cached."""
    k = round(float(th), 9)
    if k not in _NUT_CACHE:
        _NUT_CACHE[k] = float(G.theta_to_nut(min(float(th), float(np.polyval(np.asarray(NG.THETA_POLY)[::-1], NG.NUT_TRAVEL_M)))))     # the polynomial's own value at full nut travel caps the angle
    return _NUT_CACHE[k]


def jaw_gap_open(z=None):
    """open pad-to-pad gap [m] of the NYU jaws at depth z along the approach axis (default the TCP).  MODEL: gripper.jaw_gap_m."""
    return float(G.jaw_gap_m(0.0, z))


def jaw_gap_closed(z=None):
    """fully closed pad-to-pad gap [m] at depth z (default the TCP).  MODEL: gripper.jaw_gap_m at nyu_gripper.THETA_MAX_RAD."""
    return float(G.jaw_gap_m(NG.THETA_MAX_RAD, z))


def _icosphere_pts(r):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(2):
        cache, F = {}, []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                V.append((V[i] + V[j]) / np.linalg.norm(V[i] + V[j]))
                cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = F
    return np.array(V) * r * _POLY_R_FACTOR


def hull_pts(m, g):
    """collision hull vertices of geom g in its own frame and its radius about the geom origin."""
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        P = _icosphere_pts(float(m.geom_size[g][0]))
        return P, float(np.linalg.norm(P, axis=1).max())
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r, hz = float(m.geom_size[g][0]), float(m.geom_size[g][1])
        S = _icosphere_pts(r)
        P = np.vstack([S + [0, 0, hz], S - [0, 0, hz]])
        return P, float(np.linalg.norm(P, axis=1).max())
    try:
        return CL._hull_pts(m, g)
    except NotImplementedError as e:
        raise NotImplementedError(f"pick clearance: geom {m.geom(g).name or g} type {t} is not supported (box, mesh, cylinder, sphere, capsule)") from e


def box_corners(center, half, yaw):
    """world corners (8, 3) of the box centre / half extents / yaw about z."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    K = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * np.asarray(half, float)
    return K @ R.T + np.asarray(center, float)


def pts_dist(Wa, Wb, dmax=DMAX_M, depth=True):
    """distance between the convex hulls of two world point sets (negative = penetration depth); capped at dmax.  depth=False: a touching / penetrating pair returns 0.0
    without the (slow) Minkowski-hull depth."""
    dist = CL._gjk(Wa, Wb)
    if dist > 2e-5:
        return min(dist, dmax)
    if not depth:
        return 0.0
    from scipy.spatial import ConvexHull
    try:
        D = (Wa[:, None, :] - Wb[None, :, :]).reshape(-1, 3)
        H = ConvexHull(D)
        return -float(np.min(-H.equations[:, 3]))
    except Exception:
        return 0.0


def _side_of_body(name):
    return "left" if name.startswith("left_arm") else "right" if name.startswith("right_arm") else None


class PickClearance:
    def __init__(self, m, data, arms, target_name="", target_box=None, target_match_tol_m=0.01, dmax=DMAX_M, support_tol_m=0.005):
        self.m, self.arms, self.dmax = m, tuple(arms), float(dmax)
        self.d = mujoco.MjData(m)                       # private copy; `data` is never written
        self.d.qpos[:] = data.qpos
        for sd in self.arms:                            # MODEL: the hand is planned with the jaws fully open (nut 0); the snapshot's own jaw state is not used
            for jn in ("gripper_nut", "gripper_joint1", "gripper_joint2"):
                self.d.qpos[m.joint(f"{sd}_arm_{jn}").qposadr[0]] = 0.0
        if m.nmocap:
            self.d.mocap_pos[:] = data.mocap_pos
            self.d.mocap_quat[:] = data.mocap_quat
        mujoco.mj_kinematics(m, self.d)
        self.qadr = {s: np.array([m.joint(f"{s}_arm_joint{i}").qposadr[0] for i in range(1, 8)]) for s in ("left", "right")}
        self.q0 = {s: self.d.qpos[a].copy() for s, a in self.qadr.items()}      # snapshot arm configurations: an arm not named in measure() / set_q() is back here
        self.target_box = target_box                    # (center, half, yaw) or None
        self.Pt = None if target_box is None else box_corners(*target_box)
        bn = lambda g: m.body(m.geom_bodyid[g]).name or ""
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        self.floors = [(g, float(self.d.geom_xpos[g][2])) for g in range(m.ngeom)
                       if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        self.side = {g: _side_of_body(bn(g)) for g in coll}
        self.moving = [g for g in coll if self.side[g] in self.arms]
        self.is_finger = {g: "finger" in bn(g) for g in self.moving}
        self.target_geoms = self._find_target_geoms(coll, target_name, target_match_tol_m)
        self.static = [g for g in coll if g not in set(self.moving) and g not in self.target_geoms]
        excl = {(int(s) >> 16, int(s) & 0xFFFF) for s in m.exclude_signature}
        self._skip = lambda b1, b2: (min(b1, b2), max(b1, b2)) in excl or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1 or b1 == b2
        self.hp = {g: hull_pts(m, g) for g in self.moving + self.static}
        self.fingers = [g for g in self.moving if self.is_finger[g]]
        self.jaw_theta = 0.0                            # jaw hinge angle [rad] applied by set_q to every planned arm (0 = open)
        self.jaw_adr = {s_: ([int(m.joint(f"{s_}_arm_gripper_joint{k}").qposadr[0]) for k in (1, 2)], int(m.joint(f"{s_}_arm_gripper_nut").qposadr[0])) for s_ in ("left", "right")}
        self.same_pairs = self._same_arm_pairs()
        self._init_motion_bounds()
        self.Ws = {g: self._world(g) for g in self.static}
        self.cs = np.array([self.d.geom_xpos[g] for g in self.static]).reshape(-1, 3)
        self.rs = np.array([self.hp[g][1] for g in self.static])
        self.supports = set()
        if self.Pt is not None:
            for g in self.static:
                if self.side[g] is None and pts_dist(self.Pt, self.Ws[g], dmax=1.0) < support_tol_m:
                    self.supports.add(g)

    # ------------------------------------------------------------------ same-arm pairs
    def _same_arm_pairs(self):
        """geom pairs of one arm to check against each other: different bodies, not parent-child, not the two jaws of the hand (they meet when the hand is closed by design),
        not a STRUCTURAL_SAME_ARM body pair.  MuJoCo's own contact filter drops all of these, so nothing else checks them."""
        m = self.m
        out = []
        for s_ in self.arms:
            G = [g for g in self.moving if self.side[g] == s_]
            for i, g in enumerate(G):
                for h in G[i + 1:]:
                    b1, b2 = int(m.geom_bodyid[g]), int(m.geom_bodyid[h])
                    if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
                        continue
                    if self.is_finger[g] and self.is_finger[h]:
                        continue
                    n1, n2 = m.body(b1).name.split("arm_", 1)[1], m.body(b2).name.split("arm_", 1)[1]
                    if (n1, n2) in STRUCTURAL_SAME_ARM or (n2, n1) in STRUCTURAL_SAME_ARM:
                        continue
                    out.append((g, h))
        return out

    # ------------------------------------------------------------------ motion bounds (MODEL, config independent)
    def _init_motion_bounds(self):
        """rho[side] = (geoms, matrix (n_geom x 7)): rho[g, j] bounds the distance of every hull vertex of geom g from the axis of arm joint j for ANY configuration
        (0 when joint j does not move g).  MODEL: triangle inequality along the kinematic chain of the compiled model: |jnt_pos of joint j| + sum of the body offsets |body_pos|
        from joint j's body down to g's body + the largest vertex distance from g's body origin.  A configuration change dq moves every vertex of g by <= sum_j |dq_j| rho[g, j]
        (a rotation by dq about an axis moves a point by <= |dq| x its distance from the axis)."""
        m = self.m
        self.rho, self.rho_tcp = {}, {}

        def chain_len(b, jb):
            """|jnt_pos| excluded; sum of |body_pos| from body b up to (not including) body jb; None when jb is not an ancestor-or-self of b."""
            tot, c = 0.0, b
            while c != jb:
                if c == 0:
                    return None
                tot += float(np.linalg.norm(m.body_pos[c]))
                c = int(m.body_parentid[c])
            return tot
        for s_ in self.arms:
            jn = [m.joint(f"{s_}_arm_joint{i}") for i in range(1, 8)]
            jb = [int(j.bodyid[0]) for j in jn]
            jp = [float(np.linalg.norm(m.jnt_pos[j.id])) for j in jn]
            G = [g for g in self.moving if self.side[g] == s_]
            R = np.zeros((len(G), 7))
            for gi, g in enumerate(G):
                P, _ = self.hp[g]
                Rg = np.zeros(9)
                mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
                vd = float(np.linalg.norm(P @ Rg.reshape(3, 3).T + m.geom_pos[g], axis=1).max())
                for j in range(7):
                    L = chain_len(int(m.geom_bodyid[g]), jb[j])
                    if L is not None:
                        R[gi, j] = jp[j] + L + vd
            self.rho[s_] = (G, R)
            site = m.site(f"{s_}_arm_ee_grasp")
            tb = int(site.bodyid[0])
            self.rho_tcp[s_] = np.array([(jp[j] + chain_len(tb, jb[j]) + float(np.linalg.norm(site.pos))) if chain_len(tb, jb[j]) is not None else 0.0 for j in range(7)])

    def motion_bound(self, qa, qb, tcp_arm=None):
        """upper bound [m] on how far any checked hull vertex can move between the joint vectors qa and qb (dicts side -> (7,)) along the joint-space straight line, summed over the
        planned arms (two arms: the bound on their RELATIVE motion is the sum of both); tcp_arm: a TCP that carries the target box adds that arm's TCP bound once more."""
        tot = 0.0
        for s_ in self.arms:
            if s_ not in qa:
                continue
            dq = np.abs(np.asarray(qb[s_], float) - np.asarray(qa[s_], float))
            tot += float((self.rho[s_][1] @ dq).max())
        if tcp_arm is not None and tcp_arm in qa:
            tot += float(self.rho_tcp[tcp_arm] @ np.abs(np.asarray(qb[tcp_arm], float) - np.asarray(qa[tcp_arm], float)))
        return tot

    def finger_sweep_radius(self):
        """largest distance [m] of any finger hull vertex from its hinge axis (exact: the hinge is fixed in the finger body); a jaw rotation dtheta moves a vertex <= radius x dtheta."""
        m, r = self.m, 0.0
        for g in self.fingers:
            b = int(m.geom_bodyid[g])
            j = [jj for jj in range(m.njnt) if m.jnt_bodyid[jj] == b][0]
            ax, jp = m.jnt_axis[j], m.jnt_pos[j]
            P, _ = self.hp[g]
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            Q = P @ Rg.reshape(3, 3).T + m.geom_pos[g] - jp
            r = max(r, float(np.linalg.norm(Q - np.outer(Q @ ax, ax), axis=1).max()))
        return r

    def set_jaw(self, theta):
        """hinge angle [rad] of both jaws of every planned arm from now on (0 = open, nyu_gripper.THETA_MAX_RAD = closed); the nut follows (nyu_gripper.THETA_POLY)."""
        self.jaw_theta = float(theta)

    def _apply_jaw(self, qpos):
        th = self.jaw_theta
        u = 0.0 if th <= 0.0 else _theta_to_nut(th)
        for s_ in self.arms:
            (a1, a2), an = self.jaw_adr[s_]
            qpos[a1] = qpos[a2] = th
            qpos[an] = u

    # ------------------------------------------------------------------
    def name(self, g):
        return self.m.geom(g).name or f"g{g}:{self.m.body(self.m.geom_bodyid[g]).name}"

    def _world(self, g):
        P, _ = self.hp[g]
        return P @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def _find_target_geoms(self, coll, name, tol):
        m = self.m
        out = set()
        if name:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                for g in coll:
                    b = int(m.geom_bodyid[g])
                    while b != 0 and b != bid:
                        b = int(m.body_parentid[b])
                    if b == bid and self.side[g] is None:
                        out.add(g)
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0 and gid in coll and self.side[gid] is None:
                out.add(gid)
        if not out and self.target_box is not None:                 # geometric match: a non-robot geom wholly inside the target box inflated by tol
            c, h, yaw = self.target_box
            cs, sn = np.cos(yaw), np.sin(yaw)
            R = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
            for g in coll:
                if self.side[g] is not None:
                    continue
                P, _ = hull_pts(m, g)
                W = P @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
                L = (W - c) @ R
                if np.all(np.abs(L) <= np.asarray(h) + tol):
                    out.add(g)
        return out

    def hand_extents(self, side, theta=0.0):
        """(palm_front_rel, tip_rel) [m] along the ee_grasp site's z axis, relative to the site: the front of the palm (largest z of the gripper_base geoms) and the
        fingertips (largest z of the finger geoms) at jaw angle theta (0 = open).  MODEL: read from the compiled collision hulls, not hand-typed."""
        m = self.m
        keep = self.jaw_theta
        self.set_jaw(theta)
        self.set_q({})
        self.jaw_theta = keep
        site = m.site(f"{side}_arm_ee_grasp").id
        p, zt = self.d.site_xpos[site].copy(), self.d.site_xmat[site].reshape(3, 3)[:, 2].copy()
        palm, tip = -np.inf, -np.inf
        for g in self.moving:
            if self.side[g] != side:
                continue
            bn = m.body(m.geom_bodyid[g]).name
            zs = (self._world(g) - p) @ zt
            if bn.endswith("gripper_base"):
                palm = max(palm, float(zs.max()))
            elif "finger" in bn:
                tip = max(tip, float(zs.max()))
        self.set_q({})
        return palm, tip

    def jaw_center_y(self, side, z_rel=0.0):
        """lateral offset [m] of the midpoint between the two jaw pads from the ee_grasp site, along the site's y axis (the closing axis), at depth z_rel along the approach axis,
        jaws open.  MODEL: the inner (pad) surface of each jaw is the extreme y of the convex hull of its collision pieces at that depth (LP over the hull vertices); read from the
        compiled hulls.  A site on the mid-plane gives 0; the compiled NYU jaws sit +1.1 mm off."""
        from scipy.optimize import linprog
        m = self.m
        keep = self.jaw_theta
        self.jaw_theta = 0.0
        self.set_q({})
        self.jaw_theta = keep
        site = m.site(f"{side}_arm_ee_grasp").id
        p, R = self.d.site_xpos[site].copy(), self.d.site_xmat[site].reshape(3, 3).copy()
        ys = {1: [], 2: []}
        for g in self.fingers:
            if self.side[g] != side:
                continue
            k = 1 if m.body(m.geom_bodyid[g]).name.endswith("finger1") else 2
            ys[k].append((self._world(g) - p) @ R)

        def slice_y(L, sign):
            n = len(L)
            r = linprog(sign * L[:, 1], A_eq=np.vstack([np.ones(n), L[:, 2]]), b_eq=[1.0, z_rel], bounds=[(0, None)] * n)
            return r.fun * sign if r.success else None
        a = [v for v in (slice_y(L, +1) for L in ys[1]) if v is not None]     # finger1 sits at +y: its inner surface = the smallest y
        b = [v for v in (slice_y(L, -1) for L in ys[2]) if v is not None]     # finger2 sits at -y: its inner surface = the largest y
        self.set_q({})
        return float(0.5 * (min(a) + max(b)))

    def tcp(self, qs, side):
        """world position (3,) of the ee_grasp site of `side` at joint vectors qs."""
        self.set_q(qs)
        return self.d.site_xpos[self.m.site(f"{side}_arm_ee_grasp").id].copy()

    def finger_target_min(self, qs, target_shift=None, depth=True, per_finger=False, side=None):
        """min SIGNED distance [m] of the gripper jaws vs the analytic target box (negative = penetration depth; depth=True computes it, depth=False returns 0.0 for a touching or
        penetrating pair); DMAX when there is no target.  per_finger=True -> {finger1: d, finger2: d} (min over the planned arms and the finger's collision pieces).
        side: only the jaws of that arm."""
        if self.Pt is None:
            return {"finger1": self.dmax, "finger2": self.dmax} if per_finger else self.dmax
        self.set_q(qs)
        Pt = self.Pt + (0.0 if target_shift is None else np.asarray(target_shift, float))
        if per_finger:
            out = {"finger1": self.dmax, "finger2": self.dmax}
            for g in [g for g in self.fingers if side is None or self.side[g] == side]:
                k = "finger1" if self.m.body(self.m.geom_bodyid[g]).name.endswith("finger1") else "finger2"
                out[k] = min(out[k], float(pts_dist(self._world(g), Pt, self.dmax, depth)))
            return out
        return float(min([pts_dist(self._world(g), Pt, self.dmax, depth) for g in self.fingers if side is None or self.side[g] == side] or [self.dmax]))

    def set_q(self, qs):
        for s in self.arms:
            self.d.qpos[self.qadr[s]] = qs[s] if s in qs else self.q0[s]
        self._apply_jaw(self.d.qpos)
        mujoco.mj_kinematics(self.m, self.d)

    # ------------------------------------------------------------------
    def measure(self, qs, target="all", target_shift=None, target_vs_static=False, depth=True, fingers_only=False):
        """min signed distance [m] and its geom-name pair at joint vectors qs = {side: q (7,)} (arms not listed stay at their snapshot pose).  depth=False: a touching or
        penetrating pair counts as 0.0 (no penetration depth computed): exact for every positive distance, fast for the pass / fail searches.
        target="none": no moving-vs-target row.  fingers_only=True: only the gripper jaws are the moving geoms (the jaw-closing sweep: the rest of the arm stands still)."""
        self.set_q(qs)
        dmax = self.dmax
        best, pair = dmax, None
        shift = np.zeros(3) if target_shift is None else np.asarray(target_shift, float)
        Pt = None if (self.Pt is None or target == "none") else self.Pt + shift
        mov = self.fingers if fingers_only else self.moving
        Wm = {g: self._world(g) for g in mov}
        for g in mov:                                                          # floor planes
            for gf, zf in self.floors:
                v = float(Wm[g][:, 2].min()) - zf
                if v < best:
                    best, pair = v, (self.name(g), self.name(gf))
        cm = np.array([self.d.geom_xpos[g] for g in mov])
        rm = np.array([self.hp[g][1] for g in mov])
        # moving vs static
        if len(self.static):
            D = np.linalg.norm(cm[:, None, :] - self.cs[None, :, :], axis=2) - rm[:, None] - self.rs[None, :]
            for i, j in zip(*np.nonzero(D < best)):
                g, h = mov[i], self.static[j]
                if self._skip(int(self.m.geom_bodyid[g]), int(self.m.geom_bodyid[h])):
                    continue
                v = pts_dist(Wm[g], self.Ws[h], dmax, depth)
                if v < best:
                    best, pair = v, (self.name(g), self.name(h))
        # a moving geom vs another geom of its own arm (non-adjacent bodies)
        for g, h in self.same_pairs:
            if self.side[g] not in qs:                                         # an arm that is not being moved stands at its snapshot pose: its own pairs are not part of this plan
                continue
            if fingers_only and not (self.is_finger[g] or self.is_finger[h]):
                continue
            if np.linalg.norm(self.d.geom_xpos[g] - self.d.geom_xpos[h]) - self.hp[g][1] - self.hp[h][1] >= best:
                continue
            v = pts_dist(self._world(g), self._world(h), dmax, depth)
            if v < best:
                best, pair = v, (self.name(g), self.name(h))
        # moving arm vs the other moving arm
        if len(self.arms) == 2:
            L = [g for g in mov if self.side[g] == "left"]
            R = [g for g in mov if self.side[g] == "right"]
            for g in L:
                for h in R:
                    if np.linalg.norm(self.d.geom_xpos[g] - self.d.geom_xpos[h]) - self.hp[g][1] - self.hp[h][1] >= best:
                        continue
                    if self._skip(int(self.m.geom_bodyid[g]), int(self.m.geom_bodyid[h])):
                        continue
                    v = pts_dist(Wm[g], Wm[h], dmax, depth)
                    if v < best:
                        best, pair = v, (self.name(g), self.name(h))
        # moving vs the analytic target box
        if Pt is not None:
            tc = Pt.mean(axis=0)
            tr = float(np.linalg.norm(Pt - tc, axis=1).max())
            for i, g in enumerate(mov):
                if target == "no_fingers" and self.is_finger[g]:
                    continue
                if np.linalg.norm(cm[i] - tc) - rm[i] - tr >= best:
                    continue
                v = pts_dist(Wm[g], Pt, dmax, depth)
                if v < best:
                    best, pair = v, (self.name(g), "target")
            if target_vs_static:
                for j, h in enumerate(self.static):
                    if h in self.supports:
                        continue
                    if np.linalg.norm(self.cs[j] - tc) - self.rs[j] - tr >= best:
                        continue
                    v = pts_dist(Pt, self.Ws[h], dmax, depth)
                    if v < best:
                        best, pair = v, ("target", self.name(h))
        return float(best), pair
