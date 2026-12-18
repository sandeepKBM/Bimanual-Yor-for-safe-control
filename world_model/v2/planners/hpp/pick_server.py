"""pick_server.py -- STANDALONE (no repo imports; runs in the HPP env, planners.hpp.HPP_PYTHON).  SIMULATION ONLY.  H2 of the HPP plan: the teleop one-arm pick, whole body.

    HPP_PYTHON pick_server.py <abs problem.json> <abs solution.json> [--seed S]

Reads the problem.json of backends/hpp_pick_problem.py (robot URDF of the teleop model, the crop-box env, the target as an analytic box) and plans, with NO closed chain:
  goals     whole-body IK of the claw's PRE-GRASP pose (world frame, from the grasp-candidate step): the seed configuration (the candidate's own IK at the current base) and `n_goal_guesses`
            perturbations of it (base x, y, yaw, lift and the active arm free; the idle arm locked).  A goal needs its approach and lift legs.
  legs      approach (pre-grasp -> grasp) and lift (grasp -> grasp + lift_m) as straight Cartesian lines of the claw frame, orientation held, damped least squares on the ACTIVE ARM's 7 joints,
            base and lift LOCKED (the server never moves them in a leg), steps of `leg_step_m`; every sample and every midpoint must be valid in the leg's scene (approach: the target is an
            obstacle for everything but the jaws; lift: the target is a free body rigid on the claw and its pairs with the supports it stands on are removed).
  transit   core.BiRRTPlanner (+ RandomShortcut), base x, y, yaw (box bounds), lift and the active arm free, the idle arm locked at its start values, from the start to the goals that have legs.
            Validated with DiscretizedCollisionAndJointBound(step) in its own scene; the sampled coal distances judge the final path (the runbook's rule: isConfigValid alone is not trusted).
Scenes: obstacles = the env links, each a coal Box / Convex with swept-sphere radius = the clearance margin (the exact Minkowski sum); robot meshes are coal Convex.  The robot's non-arm links
vs the floor are not checked (the wheels stand on it).  Robot self pairs: the SRDF (backends/hpp_pick_export.pair_rule), at margin 0.
solution.json: {"parts": {"transit": ..., "approach": ..., "lift": ...}, "goal": {...}} or {"refused": reason, "part": ..., "detail": ...}; reasons: no_goal (no goal config with legs: the
claw pose is out of reach or its legs collide), no_path (BiRRT found none in the budget), invalid_path, stats_violation, error.
"""
import ctypes
import json
import math
import sys
import time
import traceback

import coal
import numpy as np
import pinocchio
import pyhpp.core as core
from pyhpp.manipulation import Device
from pyhpp.manipulation.urdf import loadModel

LIBC = ctypes.CDLL(None)
STATS_TOL_M = 1e-5                # the coal solver band of the 11-28 equivalence gate (USER 2026-11-28); a sampled clearance this far below its need still passes
PRUNE_M = 0.3                     # stats: pairs whose bounding spheres are farther apart than this are not measured
DLS_LAMBDA = 1e-3                 # damping of the least-squares steps (numerics)
STRAIGHTEN_MIN_WIGGLE_M = 0.01    # ASSUMED (plan-time search choice, review 2026-12-10 S4): base wiggle (m, rad) below which straightening is not tried
SHORTCUT_LOOPS = 2                # USER 2026-12-10 ("2 rounds is okay"): RandomShortcut NumberOfLoops (HPP default 5; a search budget, not a safety bound: the fine validation still judges the result)
GOAL_EXTRA_CLEAR_M = 0.010        # ASSUMED (raised to the user): a pre-grasp goal with this much clearance beyond the margin (env, target, own links) is preferred: the arm tracks its reference to ~0.03-0.08 rad (stiction), i.e. millimetres at the fingertips, and the sim arm stalled against the mug at a 5 mm pre-grasp
PRUNE_SAMPLES = 600               # configs sampled for the workspace of each robot geom (pair pruning)
PRUNE_SLACK_M = 0.15              # ASSUMED (raised to the user): dilation of that sampled workspace on top of the bounding spheres and the margin
IK_ITERS = 300                    # least-squares iterations per IK (numerics)
IK_TOL = 1e-6                     # residual accepted as "the claw is at its goal" (inf-norm of the 6-vector log: m / rad)
MAX_LEG_JUMP_RAD = 0.35           # a leg sample that moves any arm joint more than this from the previous one is a branch flip: the leg fails (numerics guard, not a safety bound)


class Refused(Exception):
    def __init__(self, reason, part, detail="", **info):
        super().__init__(f"{reason} {part} {detail}")
        self.reason, self.part, self.detail, self.info = reason, part, detail, info


def log(*a):
    print(f"[pick_server {time.time() - T0:7.2f}s]", *a, file=sys.stderr, flush=True)


T0 = time.time()


def seed(P, k):
    LIBC.srand(int(P["seed"]) * 1000 + int(k))


# ------------------------------------------------------------------------------------------------ scene of one part
class Ctx:
    """one Device + core.Problem.  kind: "transit" | "approach" | "grasp" | "lift" | "escape".  approach = every leg configuration before the grasp pose: the open fingers keep the margin from the target box (sized, or tracked) like every other link; grasp = the last approach sample and the half-step before it (the grasp envelope: jaws may be inside the box).  The target box is an anchored obstacle (transit, approach) or a free body (lift: its pose is part of the validity
    query, `valid(q, obj_pose7)`).  q = the 19 robot entries (x, y, cos, sin, lift, left 1..7, right 1..7)."""

    def __init__(self, P, kind, tight_base=None, anchor=None, planar=None):
        """anchor: the 19-entry start configuration; the robot is then loaded with its base ANCHORED at that pose (no planar root: nq = 15 = lift + 14 arm joints), the lift locked at its start value, and the pairs
        that cannot move in that scene (idle arm, chassis, carriage vs env / target) checked ONCE at the start and removed (exact: they are constant).  `planar`: the full-base Ctx whose Stats cover the same path."""
        F = P["files"]
        self.P, self.kind = P, kind
        self.anchor = None if anchor is None else np.array(anchor, float)
        self.planar = planar
        self.off = 0 if anchor is None else 4
        self.margin0 = float(P["margin_m"])                                                                                                  # CLEARANCE_MIN: self pairs and the robot's own shapes
        phase = {"transit": "transit", "escape": "transit", "approach": "approach", "grasp": "approach", "lift": "lift"}[kind]
        self.margin = float(P.get("margins_m", {}).get(phase, self.margin0))                                                                  # env / target pairs: CLEARANCE_MIN + the MEASURED cross-track of this leg's executed motion (review 2026-12-10)
        self.extra = self.margin - self.margin0
        d = self.d = Device(f"pick_{kind}")
        I = pinocchio.SE3.Identity()
        if anchor is None:
            loadModel(d, 0, "robot", "planar", F["robot_urdf"], F["robot_srdf"], I)
        else:
            yaw0 = math.atan2(float(anchor[3]), float(anchor[2]))
            loadModel(d, 0, "robot", "anchor", F["robot_urdf"], F["robot_srdf"], pinocchio.SE3(pinocchio.utils.rpyToMatrix(0.0, 0.0, yaw0), np.array([float(anchor[0]), float(anchor[1]), 0.0])))
        loadModel(d, 0, "env", "anchor", F["env_urdf"], F["env_srdf"], I)
        bk = {"transit": "target_transit", "approach": "target_transit", "grasp": "target_transit", "lift": "target_transit", "escape": "target_escape"}.get(kind)      # transit + approach / back-off legs: the SIZED box (the tracked box when tracking is on); escape: the start-scaled one
        T = P[bk] if bk in P else P["target"]
        tf = (bk + "_urdf", bk + "_srdf") if bk in P else ("target_urdf", "target_srdf")
        Tt = pinocchio.SE3(pinocchio.utils.rpyToMatrix(0.0, 0.0, float(T["yaw"])), np.array(T["center"], float))
        self.free_obj = kind == "lift"
        self.q_obj = list(np.concatenate([Tt.translation, pinocchio.Quaternion(Tt.rotation).coeffs()])) if self.free_obj else None
        if self.free_obj:
            loadModel(d, 0, "obj", "freeflyer", F[tf[0]], F[tf[1]], I)                 # the carried object is the SIZED box too (tracked: the tracked box), in the lift leg
            d.setJointBounds("obj/root_joint", [-60.0, 60.0, -60.0, 60.0, -5.0, 5.0] + [-1.01, 1.01] * 4)
        else:
            loadModel(d, 0, "obj", "anchor", F[tf[0]], F[tf[1]], Tt)
        self.n_robot = len(P["q_start"])
        bb = P["base_box"]
        if anchor is not None:
            pass
        elif tight_base is None:
            d.setJointBounds("robot/root_joint", [bb[0], bb[1], bb[2], bb[3], -1.01, 1.01, -1.01, 1.01])
        else:                                                    # base nearly locked: a small box around the start pose in (x, y, cos, sin) (never zero width: the planar sampler normalises (cos, sin))
            d.setJointBounds("robot/root_joint", [float(v) for v in tight_base])
        names = P["joints"]
        lim = P["limits"]
        act = P["active"]
        for n in names:
            lo, hi = lim[n]
            if n.startswith("left_arm_joint" if act == "right" else "right_arm_joint"):
                q = P["q_start"][P["q_map"][n]]                  # the idle arm: locked at its start value
                lo = hi = q
            if anchor is not None and n == "lift":
                lo = hi = float(anchor[P["q_map"][n]])                    # the anchored attempt is arm-only: the lift stays at its start value
            d.setJointBounds(f"robot/{n}", [lo, hi])
        self.gm = d.geomModel()
        self.names = [o.name for o in self.gm.geometryObjects]
        self.ix = {n: i for i, n in enumerate(self.names)}
        self._speedups()
        self._pairs()
        self._prune()
        if anchor is not None:
            assert d.model().nq == len(P["q_start"]) - 4, d.model().nq
            self._remove_static_pairs()
        p = self.p = core.Problem(d)
        p.addConfigValidation("CollisionValidation")
        p.addConfigValidation("JointBoundValidation")
        self.step = float(P["validation_step"])                    # the FINAL validation step (runbook 0.005)
        self.plan_step = float(P["plan_step"])                      # the step of the planner's own edge checks (coarser; the final path is re-validated at self.step)
        p.pathValidation(core.DiscretizedCollisionAndJointBound(d, self.plan_step))

    def _speedups(self):
        """robot / env meshes -> coal Convex (the MuJoCo collision shapes are convex hulls); every shape (robot, env, target) gets the swept-sphere radius margin/2 (the exact Minkowski sum: a pair is `margin` apart at coal distance 0)."""
        sw = self.P["swept"]
        m = self.margin0
        for o in self.gm.geometryObjects:
            nm = o.name
            if type(o.geometry).__name__.startswith("BVH"):
                o.geometry.buildConvexRepresentation(False)
                o.geometry = o.geometry.convex
            ex = 0.0 if (nm.startswith("robot/") or (nm.startswith("obj/") and self.free_obj)) else self.extra       # env + the anchored target carry the extra (measured cross-track); the robot's own shapes and the carried object do not
            o.geometry.setSweptSphereRadius(0.5 * m + ex)      # EVERY shape (robot, env, target) carries margin / 2: a pair is then `margin` apart when the coal distance is >= 0 -- env, target, floor and the
            o.geometry.computeLocalAABB()                  # robot's own pairs (same arm, arm vs chassis, left vs right) alike, the same rule PickClearance applies (CLEARANCE_MIN)

    def _remove_static_pairs(self):
        """anchored scene (base + lift locked): every pair of a NON-active-arm robot geom (idle arm, chassis, carriage) with the env or the target is constant.  Check them ONCE at the start; if the start is valid in the
        full scene they are valid everywhere and are removed (exact).  If the start is invalid they stay (the planner then refuses the start by name).  self.static = dict(n_removed, ok_at_start)."""
        act = self.P["active"]
        pr = core.Problem(self.d)
        pr.addConfigValidation("CollisionValidation")
        ok, _ = pr.isConfigValid(self.full(self.P["q_start"]))
        self.static = dict(n_removed=0, ok_at_start=bool(ok))
        if not ok:
            return
        n = 0
        for c in list(self.gm.collisionPairs):
            a, b = self.names[int(c.first)], self.names[int(c.second)]
            if a.startswith("robot/") == b.startswith("robot/"):
                continue
            r, e = (a, b) if a.startswith("robot/") else (b, a)
            if r.startswith(f"robot/{act}_arm_"):
                continue
            n += self._remove(r, e)
        self.static["n_removed"] = n

    def _remove(self, a, b):
        i, j = self.ix[a], self.ix[b]
        pr = pinocchio.CollisionPair(min(i, j), max(i, j))
        if self.gm.existCollisionPair(pr):
            self.gm.removeCollisionPair(pr)
            return 1
        return 0

    def _pairs(self):
        act = self.P["active"]
        names = self.names
        robot = [n for n in names if n.startswith("robot/")]
        env = [n for n in names if n.startswith("env/")]
        obj = [n for n in names if n.startswith("obj/")]
        floors = [n for n in env if n.startswith("env/floor")]
        arm = lambda n: n.startswith("robot/left_arm_") or n.startswith("robot/right_arm_")
        self.removed = 0
        for r in robot:                                          # the chassis stands on the floor
            if not arm(r):
                for f in floors:
                    self.removed += self._remove(r, f)
        idle = "left" if act == "right" else "right"
        idle_g = [n for n in robot if n.startswith(f"robot/{idle}_arm_")]
        rigid = idle_g + [n for n in robot if not arm(n)]
        for a_ in idle_g:                                        # the idle arm is locked: its pairs with itself and with the chassis never change (PickClearance: not part of this plan)
            for b_ in rigid:
                if a_ != b_:
                    self.removed += self._remove(a_, b_)
        fingers = [n for n in robot if n.startswith(f"robot/{act}_arm_finger")]
        for o in obj:
            for f in fingers if self.kind in ("grasp", "lift") else []:          # only the "grasp" scene (the final grasp configuration) and the lift let the jaws touch the target  # the jaws may touch the target in the approach and lift legs (they close on it); in the transit they keep the margin like every other link
                self.removed += self._remove(o, f)
            if not self.free_obj:
                for e in env:                                    # an anchored target vs the anchored scene: not a pair of this problem
                    self.removed += self._remove(o, e)
            else:
                for e in self.P["supports"]:                     # the lift: the target rests on its supports
                    if e in self.ix:
                        self.removed += self._remove(o, e)

    def _prune(self):
        """remove robot-vs-env pairs that can never meet: the workspace of each robot geom = the union of its bounding-sphere boxes over PRUNE_SAMPLES random configs (base x, y, yaw in the box,
        lift, the active arm in its limits; the idle arm at its locked values), dilated by PRUNE_SLACK_M + the margin; an env geom whose bounding sphere stays outside that box is no partner.
        SAMPLED bound (not a proof): the slack covers what the samples miss (tag ASSUMED PRUNE_SLACK_M); every pair that is kept is still checked exactly."""
        P = self.P
        m, dat, gd, gm = self.d.model(), self.d.data(), self.d.geomData(), self.gm
        rng = np.random.default_rng(int(P["seed"]) * 1000 + 31)
        names = self.names
        rad = np.zeros(len(names))
        for i, o in enumerate(gm.geometryObjects):
            rad[i] = float(o.geometry.aabb_radius) + float(np.linalg.norm(o.geometry.aabb_center))
        robot = [i for i, n in enumerate(names) if n.startswith("robot/")]
        lo = np.array(m.lowerPositionLimit)
        hi = np.array(m.upperPositionLimit)
        off = self.off                                                       # 19-entry q index -> model index
        qs = np.array(P["q_start"], float)
        act = P["active"]
        bb = P["base_box"]
        free = [P["q_map"][n] for n in P["joints"] if ((n == "lift" and self.anchor is None) or n.startswith(f"{act}_arm_joint"))]
        mn = np.full((len(names), 3), np.inf)
        mx = np.full((len(names), 3), -np.inf)
        for _ in range(PRUNE_SAMPLES):
            q = qs.copy()
            if self.anchor is None:
                q[0], q[1] = rng.uniform(bb[0], bb[1]), rng.uniform(bb[2], bb[3])
                yaw = rng.uniform(-np.pi, np.pi)
                q[2], q[3] = np.cos(yaw), np.sin(yaw)
            for i in free:
                q[i] = rng.uniform(lo[i - off], hi[i - off])
            qf = self.full(q)
            pinocchio.forwardKinematics(m, dat, qf)
            pinocchio.updateGeometryPlacements(m, dat, gm, gd, qf)
            for i in robot:
                t = gd.oMg[i].translation
                mn[i] = np.minimum(mn[i], t)
                mx[i] = np.maximum(mx[i], t)
        qf = self.full(qs)
        pinocchio.forwardKinematics(m, dat, qf)
        pinocchio.updateGeometryPlacements(m, dat, gm, gd, qf)
        slack = PRUNE_SLACK_M + self.margin
        n0 = len(gm.collisionPairs)
        for c in list(gm.collisionPairs):
            a, b = int(c.first), int(c.second)
            if names[a].startswith("robot/") == names[b].startswith("robot/"):
                continue
            r, e = (a, b) if names[a].startswith("robot/") else (b, a)
            if names[e].startswith("obj/"):
                continue
            ce = np.array(gd.oMg[e].translation)
            lo_ = mn[r] - rad[r] - slack - rad[e]
            hi_ = mx[r] + rad[r] + slack + rad[e]
            if np.any(ce < lo_) or np.any(ce > hi_):
                self.removed += self._remove(names[r], names[e])
        self.pruned = n0 - len(gm.collisionPairs)

    def full(self, q, obj=None):
        q = [float(v) for v in q][self.off:]                           # anchored: the 4 base entries are not part of the model
        return np.array(q + ([float(v) for v in (obj if obj is not None else self.q_obj)] if self.free_obj else []), float)

    def embed(self, Q):
        """configurations of this scene's model -> 19-entry robot configurations (the anchored base entries put back)."""
        Q = np.asarray(Q, float)
        if self.anchor is None:
            return Q
        return np.hstack([np.tile(self.anchor[:4], (len(Q), 1)), Q])

    def valid(self, q, obj=None):
        ok, rep = self.p.isConfigValid(self.full(q, obj))
        return bool(ok), str(rep)


# ------------------------------------------------------------------------------------------------ kinematics
class Kin:
    """forward kinematics / jacobians of the robot (the transit scene's model); claw frames from the SRDF grippers."""

    def __init__(self, ctx):
        self.d = ctx.d
        self.m, self.dat = ctx.d.model(), ctx.d.data()
        self.grip = {g.key(): g.data() for g in ctx.d.grippers()}
        m = self.m
        self.nv = m.nv
        self.jq = {}
        self.jv = {}
        for n in ctx.P["joints"]:
            j = m.joints[m.getJointId(f"robot/{n}")]
            self.jq[n], self.jv[n] = int(j.idx_q), int(j.idx_v)
        self.lo, self.hi = np.array(m.lowerPositionLimit), np.array(m.upperPositionLimit)
        self.base_box = ctx.P["base_box"]
        self.jmargin = float(ctx.P.get("joint_margin_rad", 0.0))        # PickCfg.joint_margin_min_rad: the IK solutions (goal, legs) stay this far inside the arm joint limits, like the pick planner's

    def pose(self, q, side):
        gr = self.grip[f"robot/{side}_claw"]
        pinocchio.forwardKinematics(self.m, self.dat, np.asarray(q, float))
        return gr, self.dat.oMi[gr.getParentJointId()] * gr.localPosition

    def ik(self, q0, side, T, vars_, weights, iters=IK_ITERS):
        """damped least squares of the claw pose onto SE3 T over the joints in `vars_` (names), `weights` (name -> cost per unit, larger = moves less).  -> (q, residual inf-norm)."""
        m, dat = self.m, self.dat
        q = np.array(q0, float).copy()
        cols = [self.jv[n] for n in vars_]
        W = np.array([weights.get(n, 1.0) for n in vars_], float)
        base_cols = [i for i, n in enumerate(vars_) if n in ("base_x", "base_y", "base_yaw")]
        err = np.inf
        for _ in range(iters):
            pinocchio.computeJointJacobians(m, dat, q)
            gr = self.grip[f"robot/{side}_claw"]
            Tc = dat.oMi[gr.getParentJointId()] * gr.localPosition
            e = pinocchio.log6(Tc.inverse() * T).vector
            err = float(np.abs(e).max())
            if err < IK_TOL * 0.1:
                break
            Jj = pinocchio.getJointJacobian(m, dat, gr.getParentJointId(), pinocchio.ReferenceFrame.LOCAL)
            J = (gr.localPosition.inverse().action @ Jj)[:, cols]
            Wi = 1.0 / W ** 2
            JW = J * Wi
            dq = JW.T @ np.linalg.solve(JW @ J.T + DLS_LAMBDA ** 2 * np.eye(6), e)
            v = np.zeros(self.nv)
            v[cols] = dq
            q = pinocchio.integrate(m, q, v)
            for n in vars_:
                if n in self.jq:
                    i = self.jq[n]
                    mg = self.jmargin if "_arm_joint" in n else 0.0
                    q[i] = min(max(q[i], self.lo[i] + mg), self.hi[i] - mg)
            q[0] = min(max(q[0], self.base_box[0]), self.base_box[1])
            q[1] = min(max(q[1], self.base_box[2]), self.base_box[3])
        return q, err


BASE_VARS = ("base_x", "base_y", "base_yaw")


def vars_of(P, kin, whole_body):
    act = P["active"]
    arm = [f"{act}_arm_joint{i}" for i in range(1, 8)]
    if not whole_body:
        return arm
    return list(BASE_VARS) + ["lift"] + arm


def add_base_cols(kin):
    """map the planar root's three velocity columns (x, y, yaw) to the names base_x, base_y, base_yaw."""
    kin.jv.update(base_x=0, base_y=1, base_yaw=2)


# ------------------------------------------------------------------------------------------------ stats
class Stats:
    """sampled coal distances over the pairs a scene validates: min over env pairs (the swept radius is part of the shape: distance >= 0 means the real clearance >= margin), self pairs, target pairs."""

    def __init__(self, ctx):
        self.ctx = ctx
        gm, names = ctx.gm, ctx.names
        self.pairs = [(int(c.first), int(c.second)) for c in gm.collisionPairs]
        self.cls = []
        for a, b in self.pairs:
            na, nb = names[a], names[b]
            if na.startswith("env/") or nb.startswith("env/"):
                e = na if na.startswith("env/") else nb
                self.cls.append("floor" if e.startswith("env/floor") else "env")
            elif na.startswith("obj/") or nb.startswith("obj/"):
                self.cls.append("target")
            else:
                self.cls.append("self")
        self.cls = np.array(self.cls)
        self.rad = np.zeros(len(names))
        for i, o in enumerate(gm.geometryObjects):
            o.geometry.computeLocalAABB()
            self.rad[i] = float(o.geometry.aabb_radius) + float(np.linalg.norm(o.geometry.aabb_center))
        self.A = np.array([a for a, _ in self.pairs])
        self.B = np.array([b for _, b in self.pairs])

    def clearance(self, Q, obj=None):
        ctx = self.ctx
        pm_, pd_ = ctx.d.model(), ctx.d.data()
        gd = ctx.d.geomData()
        best = {c: [PRUNE_M, None, -1] for c in ("env", "floor", "target", "self")}
        req, res = coal.DistanceRequest(), coal.DistanceResult()
        for k, q in enumerate(Q):
            qf = ctx.full(q, obj)
            pinocchio.forwardKinematics(pm_, pd_, qf)
            pinocchio.updateGeometryPlacements(pm_, pd_, ctx.gm, gd, qf)
            pos = np.array([gd.oMg[i].translation for i in range(len(self.rad))])
            gap = np.linalg.norm(pos[self.A] - pos[self.B], axis=1) - self.rad[self.A] - self.rad[self.B]
            for j in np.nonzero(gap < PRUNE_M)[0]:
                a, b = self.pairs[j]
                Ta, Tb = gd.oMg[a], gd.oMg[b]
                res.clear()
                coal.distance(ctx.gm.geometryObjects[a].geometry, coal.Transform3s(Ta.rotation, Ta.translation), ctx.gm.geometryObjects[b].geometry,
                              coal.Transform3s(Tb.rotation, Tb.translation), req, res)
                v = float(res.min_distance)
                c = self.cls[j]
                if v < best[c][0]:
                    best[c] = [v, [ctx.names[a], ctx.names[b]], k]
        return best


def stats_block(cl, n):
    return dict(n_samples=int(n), prune_cap_m=PRUNE_M, min_env_pair_m=cl["env"][0], worst_env_pair=cl["env"][1], min_floor_pair_m=cl["floor"][0], min_target_pair_m=cl["target"][0],
                worst_target_pair=cl["target"][1], min_self_pair_m=cl["self"][0], worst_self_pair=cl["self"][1],
                note="distances are between SWEPT shapes (margin/2 each): >= 0 = the real clearance is at least the margin, for env, target, self (non-adjacent links of the active arm, left vs right arm, arm vs chassis) alike; floor = arm links only")


def judge(out, name, cl):
    bad = {c: cl[c][:2] for c in ("env", "floor", "target", "self") if cl[c][1] is not None and cl[c][0] < -STATS_TOL_M}
    out["stats"]["ok"] = not bad
    if bad:
        raise Refused("stats_violation", name, f"sampled coal distance below its need (tol {STATS_TOL_M} m): {bad}")


# ------------------------------------------------------------------------------------------------ parts
def prange(path):
    iv = path.paramRange()
    for A, B in (("first", "second"), ("lower", "upper"), ("lo", "hi"), ("min", "max"), ("a", "b")):
        if hasattr(iv, A) and hasattr(iv, B):
            return float(getattr(iv, A)), float(getattr(iv, B))
    raise RuntimeError("interval attrs: " + str([x for x in dir(iv) if not x.startswith("_")]))


def sample_path_cfg(path, step):
    lo, hi = prange(path)
    n = max(2, int(np.ceil((hi - lo) / step)) + 1)
    return np.array([np.array(path.eval(t)[0]) for t in np.linspace(lo, hi, n)])


def cart_leg(P, ctx, kin, q_from, side, T_from, dz_or_vec, n_steps, partial=False):
    """straight Cartesian leg of the claw from its pose T_from by the world vector `dz_or_vec` (orientation held) in n_steps, the active arm only (base, lift locked), warm-started.
    -> (list of q [start first], info) or (None, info)."""
    vec = np.asarray(dz_or_vec, float)
    arm = vars_of(P, kin, False)
    qs = [np.array(q_from, float)]
    q = qs[0].copy()
    worst = 0.0
    for k in range(1, n_steps + 1):
        Tk = pinocchio.SE3(T_from.rotation, T_from.translation + vec * k / n_steps)
        q, err = kin.ik(q, side, Tk, arm, {})
        worst = max(worst, err)
        if err > IK_TOL:
            return (qs, dict(n_steps=k - 1, stopped_at=k, err=err)) if partial else (None, dict(step=k, err=err))
        jump = float(np.abs(q[[kin.jq[n] for n in arm]] - qs[-1][[kin.jq[n] for n in arm]]).max())
        if jump > MAX_LEG_JUMP_RAD:
            return (qs, dict(n_steps=k - 1, stopped_at=k, jump_rad=jump)) if partial else (None, dict(step=k, jump_rad=jump))
        qs.append(q.copy())
    return qs, dict(n_steps=n_steps, max_residual=worst)


def leg_part(P, name, ctx, qs, obj_of=None, last_ctx=None):
    """validate a leg: every sample and every midpoint valid in ctx, sampled stats judged.  obj_of(i) -> the free target's pose7 at sample i (lift).  last_ctx: the LAST sample (the grasp configuration)
    is validated and measured in this scene instead (the jaws may be inside the box there)."""
    t0 = time.time()
    Q = [qs[0]]
    O = [None if obj_of is None else obj_of(0)]
    for i in range(len(qs) - 1):
        Q += [0.5 * (qs[i] + qs[i + 1]), qs[i + 1]]
        if obj_of is not None:
            O += [0.5 * (np.array(obj_of(i)) + np.array(obj_of(i + 1))), obj_of(i + 1)]
        else:
            O += [None, None]
    for i, q in enumerate(Q):
        c_ = last_ctx if (last_ctx is not None and i >= len(Q) - 2) else ctx
        ok, rep = c_.valid(q, O[i])
        if not ok:
            raise Refused("invalid_path", name, f"leg config {i}/{len(Q)} invalid: {rep[:200]}")
    st, st_last = Stats(ctx), (Stats(last_ctx) if last_ctx is not None else None)
    cl = {c: [PRUNE_M, None, -1] for c in ("env", "floor", "target", "self")}
    for i, q in enumerate(Q):
        if i % 2 == 1 and i < len(Q) - 2:
            continue                                                  # the stats read the samples, the midpoints were validated above
        c1 = (st_last if (st_last is not None and i >= len(Q) - 2) else st).clearance([q], O[i])
        for c in cl:
            if c1[c][0] < cl[c][0]:
                cl[c] = [c1[c][0], c1[c][1], i]
    out = dict(part=name, scene=ctx.kind, validated=True, n_waypoints=len(qs), waypoints=[list(map(float, q)) for q in qs], stats=stats_block(cl, len(Q)), wall_s=time.time() - t0)
    judge(out, name, cl)
    return out


def straighten_base(ctx, Q, step):
    """BiRRT + shortcut leave random base wiggles (the base is free in a box).  Replace the base (x, y, yaw) of every waypoint by the straight line from the start to the end base pose, parametrised by the
    path's own progress (cumulative max-norm of the lift + arm change; arc length of the base when the arm and lift stand still), keep lift and arm.  Accept only if every sub-sample (<= `step` max-norm of
    the config change, the validation step) is valid in the transit scene; else return Q unchanged.  -> (Q', info)."""
    Q = np.asarray(Q, float)
    rc = float(ctx.P["chassis_corner_r_m"])
    yaw = np.unwrap(np.arctan2(Q[:, 3], Q[:, 2]))
    nb = np.hypot(np.diff(Q[:, 0]), np.diff(Q[:, 1])) + rc * np.abs(np.diff(yaw))
    na = np.abs(np.diff(Q[:, 4:], axis=0)).max(1)
    prog = np.concatenate([[0.0], np.cumsum(np.where(na > 1e-9, na, nb))])
    if prog[-1] < 1e-9:
        return Q, dict(applied=False, why="no motion")
    f = prog / prog[-1]
    R = Q.copy()
    R[:, 0] = Q[0, 0] + f * (Q[-1, 0] - Q[0, 0])
    R[:, 1] = Q[0, 1] + f * (Q[-1, 1] - Q[0, 1])
    yw = yaw[0] + f * (yaw[-1] - yaw[0])
    R[:, 2], R[:, 3] = np.cos(yw), np.sin(yw)
    wig = dict(xy_m=float(np.max(np.hypot(R[:, 0] - Q[:, 0], R[:, 1] - Q[:, 1]))), yaw_rad=float(np.max(np.abs(yw - yaw))))
    if wig["xy_m"] < STRAIGHTEN_MIN_WIGGLE_M and wig["yaw_rad"] < STRAIGHTEN_MIN_WIGGLE_M:          # nothing worth straightening: skip the 200+ checks (plan time; the executed lines are validated anyway)
        return Q, dict(applied=False, why="wiggle below the threshold", wiggle=wig, n_checked=0)
    n_checked = 0
    for i in range(len(R) - 1):
        a, b = R[i], R[i + 1]
        m = max(1, int(np.ceil(float(np.abs(b[4:] - a[4:]).max()) / step)), int(np.ceil((np.hypot(*(b[:2] - a[:2])) + rc * abs(yw[i + 1] - yw[i])) / step)))
        for j in range(0 if i == 0 else 1, m + 1):
            t = j / m
            q = a + t * (b - a)
            y = yw[i] + t * (yw[i + 1] - yw[i])
            q[2], q[3] = np.cos(y), np.sin(y)
            ok, rep = ctx.valid(q)
            n_checked += 1
            if not ok:
                return Q, dict(applied=False, why=f"invalid at segment {i} sample {j}: {rep[:120]}", n_checked=n_checked, wiggle=wig)
    return R, dict(applied=True, n_checked=n_checked, wiggle=wig)


def validate_lines(ctx, Q, step):
    """validate the straight lines the skill executes between the waypoints Q (base xy linear, yaw = the unwrapped yaw linear, lift + arm linear) at sub-samples <= `step` (max-norm of the change; base metres,
    yaw radians).  -> (True, dict(n)) or (False, dict(line, t, report, n))."""
    Q = np.asarray(Q, float)
    rc = float(ctx.P["chassis_corner_r_m"])                         # MODEL: yaw counts as the motion of the farthest chassis corner (r_c m per rad), not 1 m/rad
    yaw = np.unwrap(np.arctan2(Q[:, 3], Q[:, 2]))
    n_checked = 0
    for i in range(len(Q) - 1):
        a, b = Q[i], Q[i + 1]
        m = max(1, int(np.ceil(float(np.abs(b[4:] - a[4:]).max()) / step)), int(np.ceil((np.hypot(*(b[:2] - a[:2])) + rc * abs(yaw[i + 1] - yaw[i])) / step)))
        for j in range(0 if i == 0 else 1, m + 1):
            t = j / m
            q = a + t * (b - a)
            y = yaw[i] + t * (yaw[i + 1] - yaw[i])
            q[2], q[3] = np.cos(y), np.sin(y)
            ok, rep = ctx.valid(q)
            n_checked += 1
            if not ok:
                return False, dict(line=i, t=round(t, 3), report=rep[:200], n=n_checked)
    return True, dict(n=n_checked)


def plan_transit(P, ctx, q0, goals, k, budget=None):
    t_all = time.time()
    budget = float(P["budget_s"]["transit"] if budget is None else budget)
    out = dict(part="transit", scene="transit", budget_s=budget, plan_step=ctx.plan_step, final_step=ctx.step)
    p = ctx.p
    ok, rep = ctx.valid(q0)
    if not ok:
        raise Refused("no_path", "transit", f"start config invalid: {rep[:200]}")
    p.initConfig(ctx.full(q0))
    for g in goals:
        p.addGoalConfig(ctx.full(g))
    log("transit solve start,", len(goals), "goal configs")
    pl = core.BiRRTPlanner(p)
    pl.maxIterations(10 ** 8)
    pl.timeOut(budget)
    seed(P, 100 + k)
    t0 = time.time()
    try:
        path = pl.solve()
    except Exception as e:
        raise Refused("no_path", "transit", f"{str(e)[:300]} (solve {time.time() - t0:.1f} s, budget {budget:.0f} s)", solve_s=time.time() - t0, budget_s=budget)
    out["solve_s"] = time.time() - t0
    out["nodes"] = int(len(pl.roadmap().nodes()))
    out["length_raw"] = float(path.length())
    try:
        t1 = time.time()
        p.setParameter("PathOptimization/RandomShortcut/NumberOfLoops", core.Parameter.create(int(SHORTCUT_LOOPS)))
        path2 = core.RandomShortcut(p).optimize(path)
        out["length_short"] = float(path2.length())
        out["shortcut_s"] = time.time() - t1
        out["shortcut"] = dict(optimizers="RandomShortcut", loops=int(SHORTCUT_LOOPS), tag="USER 2026-12-10",
                                note="SimpleShortcut + RandomShortcut was measured slower (5.5 / 28.7 s vs 3.5 / 10.8 s, 4 paths) for an equal path length, so it is not used")
    except Exception as e:
        out["shortcut_err"] = str(e)[:200]
        path2 = path
        out["length_short"] = out["length_raw"]
    log("transit solved", out["solve_s"], "s; fine validation")
    dv = core.DiscretizedCollisionAndJointBound(ctx.d, ctx.step)
    r = dv.validate(path2, False)
    ok = bool(r[0]) if isinstance(r, tuple) else bool(r)
    if not ok:
        r0 = dv.validate(path, False)
        if not (bool(r0[0]) if isinstance(r0, tuple) else bool(r0)):
            raise Refused("invalid_path", "transit", f"the final path fails DiscretizedCollisionAndJointBound({ctx.step}) in its scene (planned with step {ctx.plan_step})")
        path2 = path
        out["shortcut_rejected"] = True
    # The skill executes STRAIGHT LINES between the output waypoints (base x, y, unwrapped yaw, lift, arm: linear).  Validate exactly those lines at `ctx.step` (max-norm of the config change per sub-sample);
    # when a line fails, resample the HPP path with a finer output step (0.02 -> 0.01 -> the validation step) so the executed lines follow the validated path.  Guarantee: sampled.
    for ostep in (float(P["output_step"]), 0.5 * float(P["output_step"]), float(ctx.step)):
        Q = ctx.embed(sample_path_cfg(path2, ostep))
        if ctx.anchor is None:
            Q, out["base_straightened"] = straighten_base(ctx, Q, ctx.step)
        else:
            out["base_straightened"] = dict(applied=False, why="base anchored: nothing to straighten")
        ok_lines, bad_line = validate_lines(ctx, Q, ctx.step)
        log("output step", ostep, "base straightening", out["base_straightened"], "executed lines ok", ok_lines)
        if ok_lines:
            break
    if not ok_lines:
        raise Refused("invalid_path", "transit", f"the straight lines between the output waypoints (step {ostep}) fail the validation at sub-sample step {ctx.step}: {bad_line}")
    out["executed_lines"] = dict(output_step=ostep, validation_step=float(ctx.step), n_substeps=int(bad_line["n"]), guarantee="sampled",
                                 note="straight lines between output waypoints validated at sub-samples <= validation_step (max-norm of the configuration change: joint rad / base m / yaw rad); the motion between two sub-samples is not bounded by a proof")
    out["n_waypoints"] = int(len(Q))
    out["waypoints"] = [list(map(float, q)) for q in Q]
    st = Stats(ctx.planar if ctx.planar is not None else ctx)                 # the stats of an anchored path are read in the full scene (they include the static pairs)
    cl = st.clearance(Q)
    out["stats"] = stats_block(cl, len(Q))
    out["validated"] = True
    out["goal_index"] = int(np.argmin([np.abs(np.asarray(g) - Q[-1]).max() for g in goals]))
    out["wall_s"] = time.time() - t_all
    judge(out, "transit", cl)
    return out


def start_escape(P, ctx_t, kin, q0, ctx_e_of):
    """the start is invalid in the transit scene (sized box): a straight Cartesian retreat of the active hand AWAY from the target (target centre -> hand, 3-D), 1 cm steps up to P["escape"]["max_m"], to the first
    configuration the transit scene accepts.  The leg is validated in the escape scene (the box scaled down to what the START allows, P["target_escape"]).  The rest of the transit is planned in the full sized
    box.  -> dict(qs, distance_m, n_steps, scale, stats) or Refused("start_invalid" | "start_escape")."""
    side = P["active"]
    ctx_e = ctx_e_of(q0)
    ok0, rep0 = ctx_e.valid(q0)
    if not ok0:
        raise Refused("start_invalid", "transit", f"the start configuration is invalid even against the scanned box (scale 0): {rep0[:200]}")
    _, T0 = kin.pose(q0, side)
    c = np.array(P["target"]["center"], float)
    u = np.asarray(T0.translation, float) - c
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    n = max(1, int(np.ceil(float(P["escape"]["max_m"]) / float(P["leg_step_m"]))))
    qs, ib = cart_leg(P, ctx_e, kin, q0, side, T0, u * float(P["escape"]["max_m"]), n, partial=True)
    j = next((j for j, qq in enumerate(qs) if ctx_t.valid(qq)[0]), None)
    if j is None:
        raise Refused("start_escape", "transit", f"no configuration within {P['escape']['max_m']} m straight away from the object is clear of the sized box (reached {len(qs) - 1} steps; {ib})")
    leg = leg_part(P, "escape", ctx_e, qs[:j + 1])
    return dict(qs=qs[:j + 1], distance_m=j * float(P["escape"]["max_m"]) / n, n_steps=j, scale=float(P["target_escape"].get("scale", 1.0)), stats=leg["stats"])


def goals_with_legs(P, ctx_t, ctx_a, ctx_l, kin, ctx_g=None, which=None):
    """-> (goal list of (q_pregrasp, approach qs, lift qs, obj_of), info).  The seed config first, then perturbations (ASSUMED search numbers in problem.json "goal_search")."""
    G = P["goal"]
    S = P["goal_search"]
    side = P["active"]
    T_pre = pinocchio.SE3(np.array(G["pregrasp"], float)[:3, :3], np.array(G["pregrasp"], float)[:3, 3])
    T_grasp = pinocchio.SE3(np.array(G["grasp"], float)[:3, :3], np.array(G["grasp"], float)[:3, 3])
    T_lift = pinocchio.SE3(np.array(G["lift"], float)[:3, :3], np.array(G["lift"], float)[:3, 3])
    rng = np.random.default_rng(int(P["seed"]) * 1000 + 7)
    names = vars_of(P, kin, True)
    W = {"base_x": float(S["w_base_m"]), "base_y": float(S["w_base_m"]), "base_yaw": float(S["w_base_rad"]), "lift": float(S["w_lift"])}
    q_seed = np.array(P["goal"]["seed_q"], float)
    q_start = np.array(P["q_start"], float)
    arm_idx = [kin.jq[n] for n in names if n.startswith(f"{side}_arm_joint")]
    lo, hi = kin.lo, kin.hi
    tried = []
    out = []
    fails = dict(ik=0, invalid=0, approach=0, lift=0, backoff=0)
    first_bad = {}
    n_total = 1 + int(S["n_goal_guesses"])
    for i in (range(n_total) if which is None else which):          # which = [0] first (the seed goal); the perturbed goals only after it failed (plan time, review 2026-12-10 S5)
        q = q_seed.copy()
        if i > 0:
            q[0] += rng.normal(0, S["base_xy_sigma_m"])
            q[1] += rng.normal(0, S["base_xy_sigma_m"])
            yaw = np.arctan2(q[3], q[2]) + rng.normal(0, S["base_yaw_sigma_rad"])
            q[2], q[3] = np.cos(yaw), np.sin(yaw)
            q[kin.jq["lift"]] = float(np.clip(q[kin.jq["lift"]] + rng.normal(0, S["lift_sigma_m"]), lo[kin.jq["lift"]], hi[kin.jq["lift"]]))
            q[arm_idx] = np.clip(q[arm_idx] + rng.normal(0, S["arm_sigma_rad"], len(arm_idx)), lo[arm_idx], hi[arm_idx])
            q[0] = min(max(q[0], P["base_box"][0]), P["base_box"][1])
            q[1] = min(max(q[1], P["base_box"][2]), P["base_box"][3])
        q, err = kin.ik(q, side, T_pre, names, W)
        log("goal", i, "ik residual", err)
        if err > IK_TOL:
            fails["ik"] += 1
            continue
        # the approach and lift legs, base and lift locked at q's values: legs run in scenes whose bounds are the START values, so give them q's base and lift through the ctx of this goal
        ctx_a_i, ctx_l_i = ctx_a(q), ctx_l(q)
        _, Tpre_q = kin.pose(q, side)
        n_a = max(2, int(np.ceil(float(G["standoff_m"]) / float(P["leg_step_m"]))))
        qa, ia = cart_leg(P, ctx_a_i, kin, q, side, Tpre_q, np.asarray(T_grasp.translation) - np.asarray(Tpre_q.translation), n_a)
        if qa is None:
            fails["approach"] += 1
            first_bad.setdefault("approach", ia)
            continue
        try:
            leg_a = leg_part(P, "approach", ctx_a_i, qa, last_ctx=(ctx_g(q) if ctx_g is not None else None))
        except Refused as e:
            fails["approach"] += 1
            first_bad.setdefault("approach_valid", e.detail[:160])
            continue
        # the transit ends at a BACKED-OFF goal: the pre-grasp retreated along the approach axis until the transit scene (the SIZED box) accepts it; the short leg back-off -> pre-grasp is
        # validated in the approach scene (the SIZED box, or the tracked box when tracking; the open fingers are checked against it until the grasp envelope), like the approach leg.  The pre-grasp itself is valid against that box only down to the grasp envelope.
        dvec = np.asarray(T_grasp.translation, float) - np.asarray(Tpre_q.translation, float)
        u_ax = dvec / max(float(np.linalg.norm(dvec)), 1e-9)
        n_b = max(1, int(np.ceil(float(P["backoff"]["max_m"]) / float(P["leg_step_m"]))))
        qb, ib = cart_leg(P, ctx_a_i, kin, q, side, Tpre_q, -u_ax * float(P["backoff"]["max_m"]), n_b, partial=True)
        jb = next((j for j, qq in enumerate(qb) if ctx_t.valid(qq)[0]), None)
        if jb is None:
            fails["backoff"] += 1
            first_bad.setdefault("backoff", dict(max_m=float(P["backoff"]["max_m"]), reached_steps=len(qb) - 1, info=ib))
            continue
        back_part = None
        if jb > 0:
            try:
                back_part = leg_part(P, "backoff", ctx_a_i, list(reversed(qb[:jb + 1])))
            except Refused as e:
                fails["backoff"] += 1
                first_bad.setdefault("backoff_valid", e.detail[:160])
                continue
            leg_a = dict(leg_a, waypoints=back_part["waypoints"][:-1] + leg_a["waypoints"], n_waypoints=back_part["n_waypoints"] - 1 + leg_a["n_waypoints"], backoff=dict(distance_m=jb * float(P["backoff"]["max_m"]) / n_b, n_steps=jb, stats=back_part["stats"]))
        else:
            leg_a = dict(leg_a, backoff=dict(distance_m=0.0, n_steps=0))
        q_goal = qb[jb]
        cl0 = Stats(ctx_t).clearance([q_goal])
        clear = float(min(cl0["env"][0], cl0["target"][0], cl0["self"][0]))
        _, Tg_q = kin.pose(qa[-1], side)
        n_l = max(2, int(np.ceil(float(G["lift_m"]) / float(P["leg_step_m"]))))
        ql, il = cart_leg(P, ctx_l_i, kin, qa[-1], side, Tg_q, np.array([0.0, 0.0, float(G["lift_m"])]), n_l)
        if ql is None:
            fails["lift"] += 1
            first_bad.setdefault("lift", il)
            continue
        # the free target rides on the claw: pose = claw pose x (claw pose at the grasp)^-1 x target pose
        TB = P.get("target_transit", P["target"])                                  # the carried body is the transit (sized / tracked) box: its pose frame is that box's
        T_obj0 = pinocchio.SE3(pinocchio.utils.rpyToMatrix(0.0, 0.0, float(TB["yaw"])), np.array(TB["center"], float))
        rel = Tg_q.inverse() * T_obj0

        def obj_of(j, ql=ql, rel=rel):
            Tc = kin.pose(ql[j], side)[1] * rel
            return list(np.concatenate([Tc.translation, pinocchio.Quaternion(Tc.rotation).coeffs()]))
        try:
            leg_l = leg_part(P, "lift", ctx_l_i, ql, obj_of)
        except Refused as e:
            fails["lift"] += 1
            first_bad.setdefault("lift_valid", e.detail[:160])
            continue
        out.append(dict(q=q_goal, q_pre=q, backoff_m=float(leg_a['backoff']['distance_m']), approach=leg_a, lift=leg_l, grasp_q=qa[-1], base_shift=[float(q[0] - q_start[0]), float(q[1] - q_start[1])], index=i, residual=err, clear_m=clear))
    return out, dict(n_tried=n_total, fails=fails, first_bad=first_bad, n_ok=len(out))


def main():
    a = sys.argv
    P = json.load(open(a[1]))
    outp = a[2]
    if "--seed" in a:
        P["seed"] = int(a[a.index("--seed") + 1])
    sol = dict(parts={}, seed=int(P["seed"]))
    t_start = time.time()
    try:
        ctx_t = Ctx(P, "transit")
        log("transit scene built", len(ctx_t.names), "geoms,", len(ctx_t.gm.collisionPairs), "pairs after pruning", ctx_t.pruned)
        kin = Kin(ctx_t)
        add_base_cols(kin)
        cache = {}

        def mk(kind):
            def f(q):                                                # the leg scenes only validate configs (no sampling): one per kind, the legs themselves move the active arm only
                if kind not in cache:
                    cache[kind] = Ctx(P, kind)
                return cache[kind]
            return f
        q0 = np.array(P["q_start"], float)
        start_ok = ctx_t.valid(q0)[0]
        n_total = 1 + int(P["goal_search"]["n_goal_guesses"])
        tr = None
        esc = None
        goals, info = goals_with_legs(P, ctx_t, mk("approach"), mk("lift"), kin, ctx_g=mk("grasp"), which=[0])          # the seed goal first; the perturbed goals only when it fails
        log("seed goal search done", info)
        BL = P.get("base_lock")
        seed_g = [g for g in goals if g["index"] == 0 and np.abs(np.asarray(g["q"][:5]) - q0[:5]).max() < 1e-6]       # the pick planner's own pre-grasp: base and lift as they are (the arm moves only)
        if start_ok and seed_g and BL:                                # ARM-ONLY attempt: base anchored, lift locked; the static pairs are checked once at the start (Ctx._remove_static_pairs)
            ctx_an = Ctx(P, "transit", anchor=q0, planar=ctx_t)
            sol["anchored"] = dict(static=ctx_an.static, n_pairs=len(ctx_an.gm.collisionPairs), n_pairs_full=len(ctx_t.gm.collisionPairs))
            log("anchored scene", sol["anchored"])
            if ctx_an.static["ok_at_start"]:
                try:
                    tr = plan_transit(P, ctx_an, q0, [seed_g[0]["q"]], 1, budget=float(BL["budget_s"]))
                    tr["base_locked"] = True
                    tr["goal_set"] = "seed"
                    goals = seed_g
                except Refused as e:
                    sol["anchored"]["failed"] = dict(reason=e.reason, detail=str(e.detail)[:300])
                    log("anchored arm-only attempt failed:", e.reason, str(e.detail)[:200])
        if tr is None:                                                # whole body: the remaining goals (only now)
            g2, info2 = goals_with_legs(P, ctx_t, mk("approach"), mk("lift"), kin, ctx_g=mk("grasp"), which=range(1, n_total))
            goals = goals + g2
            info = dict(n_tried=n_total, fails={k: info["fails"][k] + info2["fails"][k] for k in info["fails"]}, first_bad={**info2["first_bad"], **info["first_bad"]}, n_ok=len(goals))
            log("goal search done", info)
        sol["goal"] = dict(info=info, n=len(goals))
        if not goals:
            f_ = info["fails"]
            if (f_["approach"] + f_["backoff"]) > 0 and not P.get("tracked"):
                raise Refused("unseen_extent", "goal", "no pre-grasp configuration whose approach / back-off legs stay clear of the SIZED box (the scan sees one face: the object may be deeper / wider than the scanned box). "
                              f"Enable object tracking (--pick-track-gpu): the tracked model box replaces the sized one. {info}")
            raise Refused("no_goal", "goal", f"no pre-grasp configuration with valid approach and lift legs: {info}")
        if tr is None:
            if not start_ok:                                          # the start (READY pose: the hands next to the object) is inside the sized box: a short ESCAPE leg out of it, checked against the start-scaled box
                esc = start_escape(P, ctx_t, kin, q0, mk("escape"))
                sol["escape"] = {k: v for k, v in esc.items() if k not in ("qs",)}
                log("start escape", sol["escape"])
            pref = [g for g in goals if g["clear_m"] >= GOAL_EXTRA_CLEAR_M]
            sol["goal"]["clear_m"] = [round(g["clear_m"], 4) for g in goals]
            if pref:
                goals = [g for g in goals if g["clear_m"] >= GOAL_EXTRA_CLEAR_M or g["index"] == 0]                  # goals with the extra clearance first; if none has it, all stay (the planner's own margin is the rule)
            sol["goal"]["n_preferred"] = len(pref)
        if tr is None:
            tr = plan_transit(P, ctx_t, (q0 if esc is None else esc["qs"][-1]), [g["q"] for g in goals], 0)
            tr["base_locked"] = False
            tr["goal_set"] = "all"
        if esc is not None:                                           # the executed transit = the escape samples + the planned path (the first planned waypoint is the escape's last configuration)
            tr["waypoints"] = [list(map(float, q)) for q in esc["qs"]] + tr["waypoints"][1:]
            tr["n_waypoints"] = len(tr["waypoints"])
            tr["escape"] = {k: v for k, v in esc.items() if k not in ("qs",)}
        gsel = goals[tr["goal_index"]]
        sol["parts"] = dict(transit=tr, approach=gsel["approach"], lift=gsel["lift"])
        sol["goal"].update(selected=int(gsel["index"]), base_shift_m=gsel["base_shift"], q_pregrasp=list(map(float, gsel["q_pre"])), q_backoff=list(map(float, gsel["q"])), backoff_m=gsel["backoff_m"], q_grasp=list(map(float, gsel["grasp_q"])))
        sol["total_s"] = time.time() - t_start
    except Refused as e:
        sol.update(refused=e.reason, part=e.part, detail=e.detail, refused_info=e.info, total_s=time.time() - t_start)
    except Exception as e:
        sol.update(refused="error", part="", detail=f"{e.__class__.__name__}: {e}\n{traceback.format_exc()[-1500:]}", total_s=time.time() - t_start)
    tmp = f"{outp}.tmp"
    with open(tmp, "w") as f:
        json.dump(sol, f)
    import os
    os.replace(tmp, outp)
    print(json.dumps({k: v for k, v in sol.items() if k != "parts"}, default=str)[:2000], flush=True)


if __name__ == "__main__":
    main()
