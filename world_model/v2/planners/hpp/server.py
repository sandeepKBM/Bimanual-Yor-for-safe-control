"""server.py -- STANDALONE (no repo imports; runs in the HPP env, planners.hpp.HPP_PYTHON).  SIMULATION ONLY.  H3 of the HPP plan.

    HPP_PYTHON server.py <abs problem.json> <abs solution.json> [--parts P1,P2,P3] [--seed S] [--junctions FILE] [--junctions-only]

--seed S replaces the problem's seed (a parallel worker's seed index; recorded in solution.json).  --junctions FILE: a solution.json that holds
"junction_q" (J1, J2 as HPP configs): P2 plans between those instead of drawing its own, so workers can differ only in the planner's seed.
--junctions-only: draw J1 and J2, write them ("junction_q") and stop.

Reads the problem.json of backends/hpp_problem.py and plans the three parts of the carry, all in the single state "both grasped" (the robot holds the
crate from t = 0; closed chain; lift_1 = lift_2 locked at the start value):
  P1 lift   base LOCKED at the start pose, scene "still" (obstacles grown by m_still)           start -> J1
  P2 carry  base free, scene "move" (grown by m_move)                                            J1 -> J2
  P3 place  base LOCKED at J2's base pose, scene "still"                                         J2 -> G
J2 and G share one base pose.  base_solve "free" (USER 2026-11-29, backward solve): per guess of goal.base_guesses (guess 0 = the route-end pose),
G is projected with the base free (base + arms onto the grasp constraints, crate at the goal pose), its base pose is kept, and J2 is projected
at that base, locked; when that fails, J2 with the base free and G at J2's base (sampling.tries_per_base tries each).  base_solve "locked": the base is drawn in goal.base_region (USER 2026-11-28) around
the route-end pose and held (J2 then G per draw); without a region, the route-end pose.
J1, J2, G are drawn by projecting random configs onto the state constraints + the locked joints (base, crate pose, lift) and keeping the valid ones
(sampling numbers: problem.json "sampling", USER 2026-11-28).  Each part: ManipulationPlanner (BiRRT without a graph) -> GraphRandomShortcut
(RandomShortcut) -> validation with
DiscretizedCollisionAndJointBound(step) in its own scene -> waypoints every `validation_step_m` of path parameter, with sampled stats (coal clearance
by pair class, closed-chain residual).
Pairs: claw fingers / gripper bodies vs the crate are removed (the weld).  The crate vs the GROWN pieces of the support it rests on (start support in
P1, goal support in P3) is removed; the crate is judged against the REAL support box there ("<G>__real" link).  Real-box links are otherwise removed.
Seeding: pyhpp exposes no seed.  libc srand(seed * 1000 + k) seeds the configuration shooter and the planners, and the junction draws use a numpy rng of
the same seed.  The start environment must also fix PYTHONHASHSEED (planners/hpp_planner._env): pyhpp's constraint graph factory turns a Python set of
constraint names into a list, so their order follows the string hash.  With both fixed, the same problem gives the same solution
(tests/sim/test_hpp_repeatable.py).  The seed is recorded in solution.json.
Grasp mode (problem "mode": "grasp"; USER 2026-11-28 "ofc for 2 and 3": HPP plans the grasp).  The robot starts with free arms (grasp.start_arms)
and the crate rests on the counter; three parts come before P1:
  G0 drive  base free, arms free, scene "move", crate LOCKED (an obstacle grown by m_move)          S0 -> JB (grasp base pose B, start arms)
  G1 reach  base LOCKED at B, scene "still", crate LOCKED (body grown by m_still, tabs not grown)  JB -> JP (both claws at the pre-grasp pose)
  G2 leg    the straight Cartesian leg of each claw along its approach, JP -> JG (both claws on the tabs), solved by damped least squares (no planner)
  P1 lift   base LOCKED at B (not the start pose); P2, P3 as above.
B: first the hold-solver seeds (grasp.hold_seeds: grid cells with a hold pose, nearest first, the hold as the projection guess), then
base_solve "free" (USER 2026-11-29): the guesses grasp.base_guesses (guess 0 = the start pose), each the START of a JG projection that moves the
base with the arms (B = JG's base); "locked": draws in grasp.base_region around the start pose, held.  Per candidate JG, the leg, JB and J1 (at B,
base locked) must exist.
The crate start pose is first projected onto its contact surface (the free state's placement; CONTACT_LIFT_M of hpp_scene): it moves by ~1 mm.
Pair rules of G1 / G2: robot vs the crate body >= m_still (grown copy), claw vs its own tab >= min(grasp.own_tab_min_m,
the gap at JG), every other robot geom vs a tab >= m_still; the planner checks tabs at 0 margin and the sampled stats judge the rest.
Fixed base (problem "fixed_base": true; tasks with no base move): the base is LOCKED at the start pose in every part (P2 too: its base is anchored; J1, J2, G and the grasp
junction JG are projected at the start base pose with the base locked, sampling.base_draws draws of sampling.tries_per_base tries each); there is no base region, guess or drive (G0 is the zero-length leg).
solution.json: {"parts": {name: {...}}, "seed": int, "junctions": {...}} or {"refused": reason, "part": name, "detail": str, "parts": <parts done>}.
"""
import ctypes
import json
import sys
import time
import traceback

import coal
import numpy as np
import pinocchio
import pyhpp.core as core
import pyhpp.manipulation as pm
from pyhpp.constraints import ComparisonType, ComparisonTypes, Implicit, LockedJoint, Orientation
from pyhpp.manipulation import Device, Graph, ManipulationPlanner, Problem
from pyhpp.manipulation.constraint_graph_factory import ConstraintGraphFactory, Rule
from pyhpp.manipulation.urdf import loadModel

GR = ["robot/left_claw", "robot/right_claw"]
HD = ["crate/tab_left", "crate/tab_right"]
LIBC = ctypes.CDLL(None)
LEG_DLS_LAMBDA = 1e-3           # damping of the leg's least-squares steps (numerics, no bound)
LEG_IK_ITERS = 200              # least-squares iterations per arm and start (numerics, as the straight leg's per-step loop)
STATS_TOL_M = 1e-5               # USER 2026-11-28: the coal solver band of the 11-28 equivalence gate (BAND_M); a sampled clearance
                                 # this far below its need still passes
CLASSES = ("grown", "real", "floor", "robot_crate", "self", "crate_grown", "tab_own", "tab_other")
PRUNE_M = 0.3                   # stats: pairs whose bounding spheres are farther apart than this are not measured (the min is reported capped at it)


class Refused(Exception):
    def __init__(self, reason, part, detail="", **info):
        super().__init__(f"{reason} {part} {detail}")
        self.reason, self.part, self.detail, self.info = reason, part, detail, info


def seed(P, k):
    LIBC.srand(int(P["seed"]) * 1000 + int(k))


# ------------------------------------------------------------------------------------------------ collision speed-ups (same verdicts)
def speedups(gm, E, fast):
    """Applied to the device's geometry model BEFORE the Problem is built; the same collision rule as the plain scene.
    swept: a grown obstacle is the REAL coal Box with swept-sphere radius = the margin (= the exact Minkowski sum of the box and a ball; coal's
      box-vs-convex and box-vs-box solvers honour it: tests/sim/test_hpp_fast_equiv.py).
    robot_convex: the robot's BVH (triangle) meshes become the coal Convex of the same vertices (the MuJoCo collision meshes are convex hulls).
    -> dict(n_swept, n_convex)."""
    ns = nc = 0
    sw = E.get("swept", {})
    for o in gm.geometryObjects:
        if o.name in sw:
            o.geometry.setSweptSphereRadius(float(sw[o.name]))
            o.geometry.computeLocalAABB()
            ns += 1
        elif fast.get("robot_convex") and o.name.startswith("robot/") and type(o.geometry).__name__.startswith("BVH"):
            o.geometry.buildConvexRepresentation(False)
            o.geometry = o.geometry.convex
            nc += 1
    if len(sw) != ns:
        raise RuntimeError(f"swept obstacles not found in the geometry model: {sorted(set(sw) - {o.name for o in gm.geometryObjects})}")
    return dict(n_swept=ns, n_convex=nc)


# ------------------------------------------------------------------------------------------------ the scene of one part
class Ctx:
    """one Device + Problem + graph for one part.  env: "still" | "move"; lock_base: planar root q (4) or None; rest_support: None | "start" | "goal"
    (the crate rests on that support: its grown pieces are removed from the crate's pairs, the real box stays).
    A LOCKED base or crate is loaded as an anchor at its pose (no joint): locking it by equal joint bounds breaks HPP's sampling (the shooter
    draws the planar / freeflyer rotation ignoring the bounds, so no sample is in bounds and no RRT extension succeeds: measured 11-28, 2 nodes
    after 60 s on a free scene; anchored: solved in 8.5 s).  The part's own config ("ctx q") is then the full q without the anchored entries;
    cq(full) and full(cq) convert.  Every method takes the FULL q unless it says ctx q."""

    def __init__(self, P, env, lock_base, rest_support, part, graph="both", crate_lock=None, crate_swept=None, keep_claw_crate=False,
                 anchor=True):
        """graph "both" (the single state both grasped) | "free" (the single state free: no grasp); crate_lock: pose7 the crate is locked at (its
        pairs with the scene are then not checked); crate_swept: {crate geom: radius} grown copies (swept sphere) for this part; keep_claw_crate:
        the claw vs crate pairs are checked (the grasp parts; otherwise removed, the weld).  anchor=False: a locked base is held by equal joint
        bounds and the q stays full (equiv_check only: it judges fixed configs and never samples)."""
        F = P["files"]
        rb = "robot_open" if keep_claw_crate else "robot"               # the claw is binary (USER 2026-12-14): open in every part that does not hold the crate, closed (the hold opening) in the parts that do
        r_urdf, r_srdf = F[f"{rb}_urdf"], F[f"{rb}_srdf"]
        self.spec = dict(env=env, lock_base=None if lock_base is None else [float(v) for v in lock_base], rest_support=rest_support, part=part,
                         graph=graph, crate_lock=None if crate_lock is None else [float(v) for v in crate_lock],
                         crate_swept={k: float(v) for k, v in (crate_swept or {}).items()}, keep_claw_crate=bool(keep_claw_crate), anchor=bool(anchor))
        self.P, self.env, self.part = P, env, part
        E = P["envs"][env]
        d = self.d = Device(f"scene_{part}")
        I = pinocchio.SE3.Identity()
        self.lock_base = None if lock_base is None else [float(v) for v in lock_base]
        bounds_lock = None
        if not anchor and self.lock_base is not None:
            bounds_lock, self.lock_base = self.lock_base, None
        self.crate_lock = None if crate_lock is None else [float(v) for v in crate_lock]
        if self.lock_base is None:
            loadModel(d, 0, "robot", "planar", r_urdf, r_srdf, I)
        else:
            x, y, c, s_ = self.lock_base
            loadModel(d, 0, "robot", "anchor", r_urdf, r_srdf,
                      pinocchio.SE3(pinocchio.utils.rpyToMatrix(0.0, 0.0, float(np.arctan2(s_, c))), np.array([x, y, 0.0])))
        if self.crate_lock is None:
            loadModel(d, 0, "crate", "freeflyer", F["crate_urdf"], F["crate_srdf"], I)
        else:
            loadModel(d, 0, "crate", "anchor", F["crate_urdf"], F["crate_srdf"], pinocchio.XYZQUATToSE3(np.array(self.crate_lock, float)))
        loadModel(d, 0, "env", "anchor", F[f"env_{env}_urdf"], F[f"env_{env}_srdf"], I)
        self.nfull = len(P["q_robot"]) + 7
        q0 = np.array(list(P["q_robot"]) + list(P["crate_pose"]), float)
        self.q0 = q0                                     # FULL q
        if bounds_lock is not None:
            b = bounds_lock
            d.setJointBounds("robot/root_joint", [b[0], b[0], b[1], b[1], b[2], b[2], b[3], b[3]])
        elif self.lock_base is None:
            d.setJointBounds("robot/root_joint", [-6.0, 6.0, -6.0, 6.0, -1.01, 1.01, -1.01, 1.01])
        if self.crate_lock is None:
            d.setJointBounds("crate/root_joint", [-6.0, 6.0, -6.0, 6.0, 0.0, 3.0] + [-1.01, 1.01] * 4)
        if d.model().nq != len(self.cq(q0)):
            raise RuntimeError(f"ctx q size {d.model().nq} != {len(self.cq(q0))}")
        self.crate_swept = dict(crate_swept or {})
        for jn, i in (("robot/lift_1", P["lift_idx"][0]), ("robot/lift_2", P["lift_idx"][1])):
            d.setJointBounds(jn, [q0[i], q0[i]])
        self.gm = d.geomModel()
        self.fast = speedups(self.gm, {**E, "swept": {**E.get("swept", {}), **self.crate_swept}}, P.get("fast", {}))
        names = self.names = [o.name for o in self.gm.geometryObjects]
        ix = {n: i for i, n in enumerate(names)}
        self.ix = ix
        self.removed = 0
        rm = []
        if P["pairs"].get("remove_claw_crate", True) and not keep_claw_crate:
            rm += [(a, b) for a in P["pairs"]["claw_geoms"] for b in P["pairs"]["crate_geoms"]]
        sup = E["supports"]
        keep_real = sup[rest_support]["real"] if rest_support else None
        if crate_lock is not None:                      # the crate does not move in this part: crate vs scene is not checked
            rm += [(a, o) for a in P["pairs"]["crate_geoms"] for o in names if o.startswith("env/")]
        elif rest_support:
            rm += [(a, b) for a in P["pairs"]["crate_geoms"] for b in sup[rest_support]["pieces"]]
        for rl in E["real_links"]:
            if rl != keep_real:
                rm += [(rl, o) for o in names if o != rl and not o.startswith("env/")]
        for a, b in rm:
            self._remove(a, b)
        self.graph = graph
        self.step = float(P["validation_step_m"])
        if graph == "free" and self.crate_lock is not None:   # no grasp and nothing to place: a plain hpp-core problem (no constraint graph)
            p = self.p = core.Problem(d)
            p.addConfigValidation("CollisionValidation")
            p.addConfigValidation("JointBoundValidation")
            p.pathValidation(core.DiscretizedCollisionAndJointBound(d, self.step))
            self.g = self.state = None
            self.cons = []
            return
        p = self.p = Problem(d)
        p.addConfigValidation("CollisionValidation")
        p.addConfigValidation("JointBoundValidation")
        p.errorThreshold = 1e-3
        p.maxIterProjection = 60
        p.pathValidation(core.DiscretizedCollisionAndJointBound(d, self.step))
        g = self.g = Graph("g", d, p)
        g.maxIterations(60)
        g.errorThreshold(1e-3)
        f = ConstraintGraphFactory(g)
        f.setGrippers(GR)
        f.setObjects(["crate"], [HD], [["crate/bottom"]])
        f.environmentContacts(list(dict.fromkeys(f"env/{E['supports'][r]['geom']}_top" for r in ("start", "goal"))))   # one support under both ends: one surface
        f.setRules([Rule(GR, HD, True)] if graph == "both" else [Rule(GR, ["", ""], True)])
        f.generate()
        if graph == "both" and self.crate_lock is None and P.get("crate_level"):
            # the carried crate stays level (roll = pitch = 0, yaw free) in every state of the carry parts: the planned tilt is then 0, not whatever the closed chain allows
            # (w2 of 2026-12-10: P2 planned 63.9 deg tilt without it).  Orientation error log3(R) masked to its x, y components: zero iff R is a pure rotation about z.
            cts = ComparisonTypes()
            for _ in range(2):
                cts.append(ComparisonType.Equality)
            level = Orientation("crate_level", d, d.model().getJointId("crate/root_joint"), pinocchio.SE3.Identity(), pinocchio.SE3.Identity(), [True, True, False])
            g.addNumericalConstraintsToGraph([Implicit(level, cts, [True, True])])
        g.initialize()
        p.constraintGraph(g)
        for tn in g.getTransitionNames():
            g.setWeight(g.getTransition(tn), 1)             # the factory's loop edges have weight 0 (runbook)
        self.state = g.getState(list(g.getStateNames())[0])
        self.cons = g.getNumericalConstraintsForState(self.state)

    def _remove(self, a, b):
        i, j = self.ix[a], self.ix[b]
        pr = pinocchio.CollisionPair(min(i, j), max(i, j))
        if self.gm.existCollisionPair(pr):
            self.gm.removeCollisionPair(pr)
            self.removed += 1

    def cq(self, q):
        """FULL q -> ctx q (the anchored base / crate entries dropped)."""
        q = np.asarray(q, float)
        if len(q) != self.nfull:
            raise ValueError(f"cq: expected a full q of {self.nfull}, got {len(q)}")
        return q[(4 if self.lock_base is not None else 0):(self.nfull - 7 if self.crate_lock is not None else self.nfull)].copy()

    def full(self, c):
        """ctx q -> FULL q."""
        c = list(np.asarray(c, float))
        return np.array((self.lock_base or []) + c + (self.crate_lock or []), float)

    def projector(self, base_q, crate_pose, lock_crate=True, lock_base=True):
        """lock_base=False (backward solve, USER 2026-11-29): the planar root moves with the arms; base_q is then only the start of the projection."""
        cp = core.ConfigProjector(self.d, "cp", float(self.P["sampling"]["project_error"]), int(self.P["sampling"]["project_max_iter"]))
        for c in self.cons:
            cp.add(c, 0)
        if lock_crate:
            cp.add(LockedJoint(self.d, "crate/root_joint", np.array(crate_pose, float)), 0)
        if lock_base:
            cp.add(LockedJoint(self.d, "robot/root_joint", np.array(base_q, float)), 0)
        return cp

    def chain_error(self, q):
        e = self.g.getConfigErrorForState(self.state, self.cq(q))
        return float(np.abs(np.asarray(e[0] if isinstance(e, tuple) else e, float)).max())

    def valid(self, q):
        ok, rep = self.p.isConfigValid(self.cq(q))
        return bool(ok), str(rep)


def q_pose(q):
    """the base pose (x, y, yaw) of a full q (planar root x, y, cos, sin)."""
    return [float(q[0]), float(q[1]), float(np.arctan2(q[3], q[2]))]


def _shift(guess, pose):
    """|solved - guess|: (xy [m], yaw [deg])."""
    return [round(float(np.hypot(pose[0] - guess[0], pose[1] - guess[1])), 4),
            round(float(np.rad2deg(abs(np.arctan2(np.sin(pose[2] - guess[2]), np.cos(pose[2] - guess[2]))))), 2)]


def base_q(pose):
    x, y, yaw = pose
    return [x, y, float(np.cos(yaw)), float(np.sin(yaw))]


def pose7_to_T(p7):
    T = np.eye(4)
    T[:3, :3] = pinocchio.Quaternion(p7[6], p7[3], p7[4], p7[5]).toRotationMatrix()
    T[:3, 3] = p7[:3]
    return T


def T_to_pose7(T):
    q = pinocchio.Quaternion(T[:3, :3])
    return [float(v) for v in (*T[:3, 3], q.x, q.y, q.z, q.w)]


# ------------------------------------------------------------------------------------------------ junction sampling
def sample_junction(P, ctx, kind, k, bq=None, tries=None, guess_q=None, free_base=False):
    """J1 | J2 | G -> (q, info) or (None, info).  The crate pose (J1: the start pose raised; J2: the goal pose pulled back and raised; G: the goal
    pose), the base (default J1: start base; J2, G: goal base; `bq` overrides it) and the lift are LOCKED; the arms are projected onto the two grasp
    constraints from a random guess.  tries: default sampling.tries.  guess_q: a full q whose arms are the guess (try 0 exactly, then + noise).
    free_base (backward solve, USER 2026-11-29): bq is only the start; the base moves with the arms in the projection and info["base_q"] is the
    solved base (q[:4])."""
    S = P["sampling"]
    rng = np.random.default_rng(int(P["seed"]) * 1000 + k)
    seed(P, k)
    q0 = ctx.q0
    arms = P["mapping"]["left"] + P["mapping"]["right"]
    lo = np.array(ctx.d.model().lowerPositionLimit)
    hi = np.array(ctx.d.model().upperPositionLimit)
    mv = float(P["margins"]["move"])
    gp = P["goal"]
    if kind in ("J1", "JG"):
        bq0, cp0 = base_q(P["start_base_pose"]), np.array(P["crate_pose"], float)
    else:
        bq0, cp0 = base_q(gp["base_pose"]), np.array(P["goal_crate_pose"], float)
    bq = bq0 if bq is None else [float(v) for v in bq]
    n_tries = int(S["tries"] if tries is None else tries)
    fails = dict(project=0, chain=0, invalid=0)
    first_invalid = ""
    for t in range(n_tries):
        pose = cp0.copy()
        if kind in ("J1", "J2"):
            pose[2] += mv + rng.uniform(*S["lift_extra_m"])
        q = q0.copy()
        q[:4] = bq
        q[-7:] = pose
        rand_arms = t < int(S["random_arm_tries"]) and t % 2 == 1
        # the arm guess (a seed only): JG the hold pose of grasp.seed_q; in grasp mode the other junctions start from the drawn JG ("_arm_guess")
        guess = guess_q if guess_q is not None else (P.get("grasp", {}).get("seed_q") if kind == "JG" else P.get("_arm_guess"))
        for i in arms:
            if guess is not None and not rand_arms:
                noise = 0.0 if (t == 0 and guess_q is not None) else rng.normal(0.0, float(S["arm_noise_rad"]))
                q[i] = float(np.clip(guess[i] + noise, lo[i], hi[i]))
                continue
            q[i] = rng.uniform(max(lo[i], -3.0), min(hi[i], 3.0)) if rand_arms else q0[i] + rng.normal(0.0, float(S["arm_noise_rad"]))
            q[i] = float(np.clip(q[i], lo[i], hi[i]))
        if not ctx.projector(bq, pose, lock_base=not free_base).apply(q):
            fails["project"] += 1
            continue
        if ctx.chain_error(q) > 1e-3:
            fails["chain"] += 1
            continue
        ok, rep = ctx.valid(q)
        if not ok:
            fails["invalid"] += 1
            first_invalid = first_invalid or rep[:160]
            continue
        return q, dict(tries=t + 1, fails=fails, crate_pose=[float(v) for v in q[-7:]], base_q=[float(v) for v in (q[:4] if free_base else bq)],
                       **({"guess_base_q": [float(v) for v in bq]} if free_base else {}))
    return None, dict(tries=n_tries, fails=fails, first_invalid=first_invalid, base_q=[float(v) for v in bq])


def offset_pose(pose, off):
    """(x, y, yaw) moved by off = (dx, dy, dyaw [rad]), dx / dy in the frame of `pose`."""
    x, y, yaw = pose
    dx, dy, dyaw = off
    c, s = np.cos(yaw), np.sin(yaw)
    return [float(x + c * dx - s * dy), float(y + s * dx + c * dy), float(yaw + dyaw)]


def draw_offsets(R, n, rng):
    """n base offsets (dx, dy, dyaw [rad]) uniform in the region R (dx_m, dy_m, dyaw_deg ranges); the first is (0, 0, 0) (the nominal pose)."""
    out = [(0.0, 0.0, 0.0)]
    for _ in range(n - 1):
        out.append((rng.uniform(*R["dx_m"]), rng.uniform(*R["dy_m"]), np.deg2rad(rng.uniform(*R["dyaw_deg"]))))
    return out


def sample_goal_pair(P, ctx2, ctxg, k):
    """J2 and G at ONE base pose drawn in goal.base_region around the route-end pose (USER 2026-11-28 "ofc for 2 and 3"): per base draw, J2 is
    projected in the move scene (ctx2) and G in the still scene (ctxg, base not locked by its bounds; the projector locks it).  The first draw is the
    nominal pose.  -> (J2, G, info) or (None, None, info)."""
    S, R = P["sampling"], P["goal"].get("base_region")
    if P.get("fixed_base"):
        return sample_goal_pair_fixed(P, ctx2, ctxg, k)
    if P.get("base_solve") == "free":
        return sample_goal_pair_free(P, ctx2, ctxg, k)
    rng = np.random.default_rng(int(P["seed"]) * 1000 + 7000 + k)
    draws = []
    for b, off in enumerate(draw_offsets(R, int(S["base_draws"]), rng)):
        pose = offset_pose(P["goal"]["base_pose"], off)
        bq = base_q(pose)
        j2, i2 = sample_junction(P, ctx2, "J2", 10_000 + b, bq=bq, tries=int(S["tries_per_base"]))
        rec = dict(draw=b, offset=[float(off[0]), float(off[1]), float(np.rad2deg(off[2]))], base_pose=pose, J2=i2)
        if j2 is not None:
            g, ig = sample_junction(P, ctxg, "G", 20_000 + b, bq=bq, tries=int(S["tries_per_base"]))
            rec["G"] = ig
            if g is not None:
                draws.append(rec)
                return j2, g, dict(base_pose=pose, offset=rec["offset"], draw=b, n_draws=b + 1, draws=_brief(draws))
        draws.append(rec)
    return None, None, dict(n_draws=len(draws), draws=_brief(draws))


def sample_goal_pair_fixed(P, ctx2, ctxg, k):
    """fixed base: J2 (move scene) and G (still scene) at the START base pose, the base locked; per draw (sampling.base_draws, as the locked base solve) J2 then G from J2's
    arms, sampling.tries_per_base tries each.  -> (J2, G, info) or (None, None, info)."""
    S = P["sampling"]
    bq = base_q(P["start_base_pose"])
    draws = []
    for b in range(int(S["base_draws"])):
        j2, i2 = sample_junction(P, ctx2, "J2", 10_000 + b, bq=bq, tries=int(S["tries_per_base"]))
        rec = dict(draw=b, J2=i2)
        if j2 is not None:
            g, ig = sample_junction(P, ctxg, "G", 20_000 + b, bq=bq, tries=int(S["tries_per_base"]), guess_q=j2)
            rec["G"] = ig
            if g is not None:
                draws.append(rec)
                return j2, g, dict(base_solve="fixed", base_pose=[float(v) for v in P["start_base_pose"]], draw=b, n_draws=b + 1, draws=_brief(draws))
        draws.append(rec)
    return None, None, dict(base_solve="fixed", n_draws=len(draws), draws=_brief(draws))


def sample_goal_pair_free(P, ctx2, ctxg, k):
    """backward solve at the shelf end (USER 2026-11-29 "yes build it, both ends"): per guess in goal.base_guesses, G first (crate locked at the
    goal pose, base and arms projected together in the still scene) -> its base pose bg; then J2 at bg (base LOCKED, crate pulled back and raised,
    move scene), with G's arms as the guess; when that fails, the other order (J2 free, then G at J2's base).  -> (J2, G, info) or (None, None, info)."""
    S = P["sampling"]
    n_t = int(S["tries_per_base"])
    draws = []
    for b, guess in enumerate(P["goal"]["base_guesses"]):
        rec = dict(draw=b, guess=[float(v) for v in guess])
        # order 1: G free -> J2 at G's base.  order 2 (when order 1 fails): J2 free -> G at J2's base.  Both junctions must share one base
        # (P3 locks it); fixing the base from G alone can leave J2 out of reach (drawn world 9, 11-29: J2 failed at G's base in 58 of 60 guesses).
        for order, (k1, c1, s1, k2, c2, s2) in enumerate((("G", ctxg, 20_000, "J2", ctx2, 10_000), ("J2", ctx2, 50_000, "G", ctxg, 60_000))):
            q1, i1 = sample_junction(P, c1, k1, s1 + b, bq=base_q(guess), tries=n_t, free_base=True)
            rec[f"o{order}_{k1}"] = i1
            if q1 is None:
                continue
            pose = q_pose(q1)
            q2, i2 = sample_junction(P, c2, k2, s2 + b, bq=[float(v) for v in q1[:4]], tries=n_t, guess_q=q1)
            rec[f"o{order}_{k2}"] = i2
            if q2 is None:
                continue
            j2, g = (q2, q1) if k1 == "G" else (q1, q2)
            rec.update(base_pose=pose, shift_m_deg=_shift(guess, pose), order=["G first", "J2 first"][order])
            draws.append(rec)
            return j2, g, dict(base_solve="free", base_pose=pose, guess=rec["guess"], shift_m_deg=rec["shift_m_deg"], order=rec["order"], draw=b,
                               n_draws=b + 1, draws=_brief(draws))
        draws.append(rec)
    return None, None, dict(base_solve="free", n_draws=len(draws), draws=_brief(draws))


def _brief(draws):
    """the draw records without the long fields (each J2 / G info keeps tries, fails, the first invalid report)."""
    out = []
    for r in draws:
        o = dict(draw=r["draw"], **{k_: r[k_] for k_ in ("offset", "guess", "base_pose", "shift_m_deg", "order") if k_ in r})
        for kk in ("J2", "G", "o0_G", "o0_J2", "o1_J2", "o1_G"):
            if kk in r:
                o[kk] = {a: r[kk][a] for a in ("tries", "fails", "first_invalid") if a in r[kk]}
        out.append(o)
    return out


# ------------------------------------------------------------------------------------------------ path handling
def prange(path):
    iv = path.paramRange()
    for A, B in (("first", "second"), ("lower", "upper"), ("lo", "hi"), ("min", "max"), ("a", "b")):
        if hasattr(iv, A) and hasattr(iv, B):
            return float(getattr(iv, A)), float(getattr(iv, B))
    raise RuntimeError("interval attrs: " + str([x for x in dir(iv) if not x.startswith("_")]))


def describe(r, ctx):
    """text of a validate() result (ok, valid part, report)."""
    if not isinstance(r, tuple):
        return str(bool(r))
    rep = r[2] if len(r) > 2 else None
    try:
        what = f"param {float(rep.parameter):.4f}, {rep.configurationReport!s}" if hasattr(rep, "parameter") else ""
    except Exception:
        what = ""
    try:
        o = [getattr(rep, k).name for k in ("object1", "object2")]
    except Exception:
        o = []
    return f"ok={bool(r[0])} {o} {what}"


def sample_path(path, step):
    lo, hi = prange(path)
    n = max(2, int(np.ceil((hi - lo) / step)) + 1)
    return np.array([np.array(path.eval(t)[0]) for t in np.linspace(lo, hi, n)])


JUMP_FACTOR = 10.0     # ASSUMED (USER 2026-12-10 carry-path fixes): consecutive waypoints further apart than this x the median spacing are a jump.  Basis: the 2 cached solutions of 2026-12-10 (6 parts each) have max / median <= 1.4 on every continuous part, 341 on the P2 that left the closed chain
MAX_SPLIT = 6          # ASSUMED: a jumping pair is split at the midpoint of the path parameter at most this many times (spacing / 64) before the path counts as discontinuous


def align_quaternions(Q):
    """flip the sign of the crate quaternion (the last 4 entries of a ctx q with a free crate) where it differs from the previous row's: q and -q are one orientation, and the waypoints are
    differenced and interpolated linearly.  In place on the list of rows."""
    for i in range(1, len(Q)):
        if float(np.dot(Q[i][-4:], Q[i - 1][-4:])) < 0.0:
            Q[i][-4:] *= -1.0


def sample_path_checked(path, step, name, crate_free):
    """sample_path, plus the continuity check on the HPP metric: the largest joint change between consecutive samples vs the median spacing (JUMP_FACTOR).  A jumping pair is
    resampled (midpoints of the path parameter, MAX_SPLIT rounds); a pair that still jumps means the path is not continuous at the validation resolution (a projected edge that
    flipped its branch): the linear interpolation between such waypoints leaves the closed chain, so the part is refused (Refused("discontinuous_path")).
    crate_free: the ctx q ends with the crate pose (the crate is not locked), whose quaternion signs are made consistent first (align_quaternions).  -> (Q, info)."""
    lo, hi = prange(path)
    n = max(2, int(np.ceil((hi - lo) / step)) + 1)
    ts = list(np.linspace(lo, hi, n))
    Q = [np.array(path.eval(t)[0]) for t in ts]

    def spacing():
        if crate_free:
            align_quaternions(Q)
        return np.array([float(np.abs(Q[i + 1] - Q[i]).max()) for i in range(len(Q) - 1)])
    d = spacing()
    pos = d[d > 1e-9]
    med = float(np.median(pos)) if len(pos) else 0.0
    thr = JUMP_FACTOR * med
    n_ins = 0
    for _ in range(MAX_SPLIT):
        bad = [i for i in range(len(d)) if d[i] > thr > 0.0]
        if not bad:
            break
        for i in reversed(bad):
            tm = 0.5 * (ts[i] + ts[i + 1])
            ts.insert(i + 1, tm)
            Q.insert(i + 1, np.array(path.eval(tm)[0]))
            n_ins += 1
        d = spacing()
    jumps = [i for i in range(len(d)) if d[i] > thr > 0.0]
    info = dict(median_spacing=med, max_spacing=float(d.max()) if len(d) else 0.0, jump_factor=JUMP_FACTOR, n_inserted=n_ins, n_jumps=len(jumps),
                tag="JUMP_FACTOR, MAX_SPLIT ASSUMED (USER 2026-12-10 carry-path fixes)")
    if jumps:
        raise Refused("discontinuous_path", name, f"{len(jumps)} consecutive waypoint pairs jump (max joint change {d[jumps[0]]:.3f} vs median spacing {med:.4f}, x{JUMP_FACTOR} limit) "
                                                 f"after {MAX_SPLIT} midpoint splits: the interpolation between them leaves the closed chain")
    return np.array(Q), info


def crate_tilt_deg(Q):
    """tilt [deg] of the crate z axis vs the world z over ctx q rows whose last 7 entries are the crate pose (x y z qx qy qz qw)."""
    q = np.asarray(Q, float)[:, -4:]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1.0, 1.0)))


class Stats:
    """sampled clearances (coal) by pair class over the pairs the part's validator checks, and the closed-chain residual."""

    def __init__(self, ctx):
        self.ctx = ctx
        gm = ctx.gm
        names = ctx.names
        E = ctx.P["envs"][ctx.env]
        grown, real = set(E["grown_pieces"]), set(E["real_links"])
        self.pairs = [(int(c.first), int(c.second)) for c in gm.collisionPairs]
        self.cls = []
        for a, b in self.pairs:
            na, nb = names[a], names[b]
            env = [n for n in (na, nb) if n.startswith("env/")]
            if env:
                e = env[0]
                self.cls.append("grown" if e in grown else "real" if e in real else "floor")
            elif na.startswith("crate/") or nb.startswith("crate/"):
                c_, r_ = (na, nb) if na.startswith("crate/") else (nb, na)
                tabs = ctx.P.get("grasp", {}).get("tabs", {})                 # {side: crate geom of that tab}
                if c_ in ctx.crate_swept:
                    self.cls.append("crate_grown")
                elif c_ in tabs.values():
                    side = next(s_ for s_, g_ in tabs.items() if g_ == c_)
                    own = r_ in ctx.P["pairs"]["claw_geoms"] and f"/{side}_" in r_
                    self.cls.append("tab_own" if own else "tab_other")
                else:
                    self.cls.append("robot_crate")
            else:
                self.cls.append("self")
        self.rad = np.zeros(len(names))
        for i, o in enumerate(gm.geometryObjects):
            o.geometry.computeLocalAABB()
            self.rad[i] = float(o.geometry.aabb_radius) + float(np.linalg.norm(o.geometry.aabb_center))
        self.A = np.array([a for a, _ in self.pairs])
        self.B = np.array([b for _, b in self.pairs])
        crad = [ctx.crate_swept.get(names[a], ctx.crate_swept.get(names[b], 0.0)) for a, b in self.pairs]
        self.offset = np.array([float(E["grow_m"]) if c == "grown" else float(r_) if c == "crate_grown" else 0.0 for c, r_ in zip(self.cls, crad)])
        self.cls = np.array(self.cls)
        sup = E["supports"]
        self.handles = {h.key(): h.data() for h in ctx.d.handles()}
        self.grip = {g.key(): g.data() for g in ctx.d.grippers()}

    def clearance(self, Q):
        """-> {class: (min distance of the pair, the pair, sample index)}; the 'grown' class is also given as the REAL distance (+ grow_m)."""
        ctx = self.ctx
        d, gm = ctx.d, ctx.gm
        pm_, pd_ = d.model(), d.data()
        gd = d.geomData()
        best = {c: [PRUNE_M, None, -1] for c in CLASSES}
        req, res = coal.DistanceRequest(), coal.DistanceResult()
        for k, q in enumerate(Q):
            pinocchio.forwardKinematics(pm_, pd_, q)
            pinocchio.updateGeometryPlacements(pm_, pd_, gm, gd, q)
            pos = np.array([gd.oMg[i].translation for i in range(len(self.rad))])
            gap = np.linalg.norm(pos[self.A] - pos[self.B], axis=1) - self.rad[self.A] - self.rad[self.B] + self.offset
            for j in np.nonzero(gap < PRUNE_M)[0]:
                a, b = self.pairs[j]
                Ta, Tb = gd.oMg[a], gd.oMg[b]
                res.clear()
                coal.distance(gm.geometryObjects[a].geometry, coal.Transform3s(Ta.rotation, Ta.translation), gm.geometryObjects[b].geometry,
                              coal.Transform3s(Tb.rotation, Tb.translation), req, res)
                v = float(res.min_distance) + self.offset[j]
                c = self.cls[j]
                if v < best[c][0]:
                    best[c] = [v, [ctx.names[a], ctx.names[b]], k]
        return best

    def residual(self, Q):
        """left-hand vs right-hand crate pose (T_hand * T_handle^-1): max translation [m] and rotation [rad] over Q."""
        d = self.ctx.d
        tr, rot = 0.0, 0.0
        for q in Q:
            d.currentConfiguration(q)
            d.computeForwardKinematics(3)
            data = d.data()
            B = []
            for gk, hk in zip(GR, HD):
                g, h = self.grip[gk], self.handles[hk]
                Tg = data.oMi[g.getParentJointId()] * g.localPosition
                B.append(Tg * h.localPosition.inverse())
            e = B[0].inverse() * B[1]
            tr = max(tr, float(np.linalg.norm(e.translation)))
            rot = max(rot, float(np.linalg.norm(pinocchio.log3(e.rotation))))
        return tr, rot


# ------------------------------------------------------------------------------------------------ one part
def judge(out, name, cl, need, ctx=None):
    """the sampled stats verdict: every class with a pair needs its distance (tolerance STATS_TOL_M); raises Refused(stats_violation).
    ctx: the part's context; its constructor arguments are stored (ctx_spec) so --recheck rebuilds the same scene."""
    bad = {c: cl[c][:2] for c, m in need.items() if cl[c][1] is not None and cl[c][0] < m - STATS_TOL_M}
    out["stats"]["ok"] = not bad
    out["stats"]["need_m"] = need
    if ctx is not None:
        out["ctx_spec"] = ctx.spec
    if bad:
        raise Refused("stats_violation", name, f"sampled coal clearance below its need (tol {STATS_TOL_M} m): {bad}", solve_s=out.get("solve_s"))


def release_open(P, base, q):
    """the claws open at the placed pose (USER 2026-12-14: the claw is binary): the open claws at the full q of the end of P3, the crate on the goal.  Refused(release_blocked) when a claw
    would touch the crate, a tab or the goal support (grown by the still margin).  One configuration, sampled: the jaw motion between closed and open is not swept."""
    q = np.asarray(q, float)
    ctx = Ctx(P, "still", base, None, "release", graph="free", crate_lock=[float(v) for v in q[-7:]], keep_claw_crate=True)
    cl = Stats(ctx).clearance([ctx.cq(q)])
    need = dict(grown=float(P["margins"]["still"]), real=0.0, floor=0.0, robot_crate=0.0, tab_own=0.0, tab_other=0.0)
    bad = {c: cl[c][:2] for c, m in need.items() if cl[c][1] is not None and cl[c][0] < m - STATS_TOL_M}
    if bad:
        raise Refused("release_blocked", "P3", f"the claws cannot open at the placed pose: {bad}")
    return {c: cl[c][0] for c in need if cl[c][1] is not None}


def stats_block(st, cl, Q):
    tr, rot = st.residual(Q) if st.ctx.graph == "both" else (None, None)          # Q: ctx q
    return dict(n_samples=int(len(Q)), prune_cap_m=PRUNE_M,
                min_grown_pair_real_clearance_m=cl["grown"][0], worst_grown_pair=cl["grown"][1],
                min_real_support_pair_m=cl["real"][0], worst_real_support_pair=cl["real"][1],
                min_floor_pair_m=cl["floor"][0], min_robot_crate_pair_m=cl["robot_crate"][0], min_self_pair_m=cl["self"][0],
                min_crate_grown_pair_real_m=cl["crate_grown"][0], worst_crate_grown_pair=cl["crate_grown"][1],
                min_tab_own_m=cl["tab_own"][0], min_tab_other_m=cl["tab_other"][0], worst_tab_other_pair=cl["tab_other"][1],
                closed_chain_residual_max_m=tr, closed_chain_residual_max_rad=rot,
                note="real clearance = coal distance to a grown piece / copy + its growth (exact); the floor is not grown")


def plan_part(P, name, ctx, qi, qg, k, extra_need=None):
    t_all = time.time()
    budget = float(P["budget_s"][name])
    out = dict(part=name, seed=int(P["seed"]), solve_seed_index=k, budget_s=budget, scene=ctx.env, pairs_removed=int(ctx.removed))
    mtag = P["margins"]["tags"]
    out["margin_m"] = float(P["margins"]["still" if ctx.env == "still" else "move"])
    out["margin_tag"] = mtag["m_still" if ctx.env == "still" else "m_move"]
    out["grow_m"] = float(P["envs"][ctx.env]["grow_m"])
    p = ctx.p
    for q, what in ((qi, "start"), (qg, "goal")):
        ok, rep = ctx.valid(q)
        if not ok:
            raise Refused("no_path", name, f"{what} config invalid: {rep[:200]}")
    p.initConfig(ctx.cq(qi))
    p.addGoalConfig(ctx.cq(qg))
    pl = ManipulationPlanner(p) if ctx.g is not None else core.BiRRTPlanner(p)
    pl.maxIterations(10 ** 8)
    pl.timeOut(budget)
    seed(P, 100 + k)
    t0 = time.time()
    try:
        path = pl.solve()
    except Exception as e:                                                   # no path within the budget (the planner raises)
        out["solve_s"] = time.time() - t0
        raise Refused("no_path", name, f"{str(e)[:300]} (solve {out['solve_s']:.1f} s, budget {budget:.0f} s)",
                      solve_s=out["solve_s"], budget_s=budget)
    out["solve_s"] = time.time() - t0
    out["nodes"] = int(len(pl.roadmap().nodes()))
    out["length_raw"] = float(path.length())
    t1 = time.time()
    try:
        path2 = (pm.GraphRandomShortcut(p) if ctx.g is not None else core.RandomShortcut(p)).optimize(path)
        out["length_short"] = float(path2.length())
    except Exception as e:
        out["shortcut_err"] = str(e)[:200]
        path2 = path
        out["length_short"] = out["length_raw"]
    out["shortcut_s"] = time.time() - t1
    dv = core.DiscretizedCollisionAndJointBound(ctx.d, ctx.step)
    r = dv.validate(path2, False)
    ok = bool(r[0]) if isinstance(r, tuple) else bool(r)
    out["validated"] = ok
    out["validation_step_m"] = ctx.step
    if not ok:
        r0 = dv.validate(path, False)
        ok0 = bool(r0[0]) if isinstance(r0, tuple) else bool(r0)
        out["shortcut_rejected"] = (f"the shortcut path fails DiscretizedCollisionAndJointBound({ctx.step}) ({describe(r, ctx)}); "
                                    f"raw path valid: {ok0}")
        if not ok0:
            raise Refused("invalid_path", name, f"final path fails DiscretizedCollisionAndJointBound({ctx.step}) in its scene: {describe(r0, ctx)}")
        path2 = path                                      # the raw planner path passed the 5 mm validation: it is the final path
        out["length_short"] = out["length_raw"]
        out["validated"] = True
    Q, out["continuity"] = sample_path_checked(path2, ctx.step, name, crate_free=ctx.crate_lock is None)
    if ctx.graph == "both" and ctx.crate_lock is None and P.get("crate_tilt_max_deg") is not None:      # the carry parts: the planned crate tilt vs the task's U limit (server.crate_tilt_deg)
        tl = crate_tilt_deg(Q)
        out["crate_tilt_max_deg"] = float(tl.max())
        if tl.max() >= float(P["crate_tilt_max_deg"]):
            raise Refused("tilt_violation", name, f"planned crate tilt {tl.max():.1f} deg >= the limit {float(P['crate_tilt_max_deg']):.1f} deg (sample {int(tl.argmax())} of {len(tl)})")
    out["n_waypoints"] = int(len(Q))
    out["waypoints"] = [ctx.full(q).tolist() for q in Q]              # FULL q; Q (ctx q) is what the stats read
    st = Stats(ctx)
    cl = st.clearance(Q)
    out["stats"] = stats_block(st, cl, Q)
    out["wall_s"] = time.time() - t_all
    # isConfigValid is stateful (runbook, 11-28: a 2.5 mm crate-vs-shelf penetration passed right after a valid call), so the planner's own
    # validation can pass a penetrating config.  The sampled coal distances judge the path here: grown pairs need the margin, the rest no penetration.
    need = dict(grown=out["margin_m"], real=0.0, floor=0.0, robot_crate=0.0, self=0.0, crate_grown=out["margin_m"], tab_own=0.0, tab_other=0.0)
    need.update(extra_need or {})
    judge(out, name, cl, need, ctx)
    return out


# ------------------------------------------------------------------------------------------------ grasp mode
def claw_pose(ctx, q, side):
    d = ctx.d
    m, dat = d.model(), d.data()
    gr = {g.key(): g.data() for g in d.grippers()}[f"robot/{side}_claw"]
    pinocchio.forwardKinematics(m, dat, q)
    return gr, dat.oMi[gr.getParentJointId()] * gr.localPosition


def grasp_leg(P, ctx, qg):
    """the leg JP -> JG: each claw on a straight line along its approach (grasp.approach[side], world) from pregrasp_m back to the grasp, orientation
    held, steps of grasp.leg_step_m; solved from JG backwards by damped least squares on that arm's 7 joints (joint limits held).
    -> (list of configs JP first .. JG last, info) or (None, info)."""
    G = P["grasp"]
    m, dat = ctx.d.model(), ctx.d.data()
    n = max(2, int(np.ceil(float(G["pregrasp_m"]) / float(G["leg_step_m"]))))
    lo, hi = np.array(m.lowerPositionLimit), np.array(m.upperPositionLimit)
    q = np.array(qg, float).copy()
    legs = [q.copy()]
    T0 = {}
    for s in ("left", "right"):
        T0[s] = claw_pose(ctx, q, s)[1].copy()
    worst = 0.0
    for k in range(1, n + 1):
        u = float(G["pregrasp_m"]) * k / n
        for s in ("left", "right"):
            gr, _ = claw_pose(ctx, q, s)
            jids = [m.getJointId(f"robot/{s}_arm_joint{i + 1}") for i in range(7)]
            vi = [m.joints[j].idx_v for j in jids]
            qi = [m.joints[j].idx_q for j in jids]
            tgt = pinocchio.SE3(T0[s].rotation, T0[s].translation - u * np.array(G["approach"][s], float))
            err = None
            for _ in range(200):
                pinocchio.computeJointJacobians(m, dat, q)
                Tc = dat.oMi[gr.getParentJointId()] * gr.localPosition
                e = pinocchio.log6(Tc.inverse() * tgt).vector
                err = float(np.linalg.norm(e))
                if err < 1e-8:
                    break
                Jj = pinocchio.getJointJacobian(m, dat, gr.getParentJointId(), pinocchio.ReferenceFrame.LOCAL)
                J = (gr.localPosition.inverse().action @ Jj)[:, vi]
                dq = J.T @ np.linalg.solve(J @ J.T + LEG_DLS_LAMBDA ** 2 * np.eye(6), e)
                q[qi] = np.clip(q[qi] + dq, lo[qi], hi[qi])
            worst = max(worst, err)
            if err > 1e-6:
                return None, dict(step=k, side=s, err=err)
        legs.append(q.copy())
    return legs[::-1], dict(n_steps=n, max_err=worst)


def pregrasp_q(P, ctx, ctx_valid, qg, rng, tries):
    """bent leg (USER 2026-11-29 "yes to 2"): a config with each claw at its pregrasp pose (pregrasp_m back along grasp.approach[side] from its pose
    at JG, orientation held), by damped least squares on each arm's 7 joints (joint limits held) from `tries` starts: JG's arms first, then
    uniform draws in the joint limits.  The path JP -> JG is then planned (plan_part), not a straight line.  ctx: kinematics on the FULL q (no
    anchors, as grasp_leg); ctx_valid: the scene the config must be valid in.  -> (q, info) or (None, info)."""
    G = P["grasp"]
    m, dat = ctx.d.model(), ctx.d.data()
    lo, hi = np.array(m.lowerPositionLimit), np.array(m.upperPositionLimit)
    qg = np.array(qg, float)
    tgt, idx = {}, {}
    for s in ("left", "right"):
        gr, T = claw_pose(ctx, qg, s)
        tgt[s] = (gr, pinocchio.SE3(T.rotation, T.translation - float(G["pregrasp_m"]) * np.array(G["approach"][s], float)))
        jids = [m.getJointId(f"robot/{s}_arm_joint{i + 1}") for i in range(7)]
        idx[s] = ([m.joints[j].idx_v for j in jids], [m.joints[j].idx_q for j in jids])
    fails = []
    for t in range(int(tries)):
        q = qg.copy()
        if t > 0:
            for s in ("left", "right"):
                qi = idx[s][1]
                q[qi] = rng.uniform(lo[qi], hi[qi])
        err = {}
        for s in ("left", "right"):
            gr, T1 = tgt[s]
            vi, qi = idx[s]
            for _ in range(LEG_IK_ITERS):
                pinocchio.computeJointJacobians(m, dat, q)
                Tc = dat.oMi[gr.getParentJointId()] * gr.localPosition
                e = pinocchio.log6(Tc.inverse() * T1).vector
                err[s] = float(np.linalg.norm(e))
                if err[s] < 1e-8:
                    break
                Jj = pinocchio.getJointJacobian(m, dat, gr.getParentJointId(), pinocchio.ReferenceFrame.LOCAL)
                J = (gr.localPosition.inverse().action @ Jj)[:, vi]
                dq = J.T @ np.linalg.solve(J @ J.T + LEG_DLS_LAMBDA ** 2 * np.eye(6), e)
                q[qi] = np.clip(q[qi] + dq, lo[qi], hi[qi])
        if max(err.values()) > 1e-6:
            fails.append(dict(t=t, err=round(max(err.values()), 9)))
            continue
        ok, rp = ctx_valid.valid(q)
        if not ok:
            fails.append(dict(t=t, invalid=rp[:120]))
            continue
        return q, dict(tries=t + 1, fails=fails[-5:])
    return None, dict(tries=int(tries), fails=fails[-5:])


def leg_part(P, name, ctx, legs, need):
    """a part given as configs (the grasp leg; or [q, q] when the part's ends coincide): every config and every midpoint valid in ctx, the sampled
    stats judged with `need`."""
    t0 = time.time()
    still = ctx.env == "still"
    out = dict(part=name, seed=int(P["seed"]), scene=ctx.env, pairs_removed=int(ctx.removed),
               margin_m=float(P["margins"]["still" if still else "move"]),
               margin_tag=P["margins"]["tags"]["m_still" if still else "m_move"], grow_m=float(P["envs"][ctx.env]["grow_m"]), solve_s=0.0, nodes=0,
               shortcut_s=0.0)
    Q = [legs[0]]
    for a, b in zip(legs[:-1], legs[1:]):
        Q += [0.5 * (a + b), b]
    for i, q in enumerate(Q):
        ok, rep_ = ctx.valid(q)
        if not ok:
            raise Refused("invalid_path", name, f"leg config {i}/{len(Q)} invalid: {rep_[:200]}")
    Q = np.array([ctx.cq(q) for q in Q])                              # ctx q for the stats
    out.update(validated=True, validation_step_m=float(P["grasp"]["leg_step_m"]) / 2, n_waypoints=int(len(Q)),
               waypoints=[ctx.full(q).tolist() for q in Q],
               length_raw=float(P["grasp"]["pregrasp_m"]), length_short=float(P["grasp"]["pregrasp_m"]))
    st = Stats(ctx)
    cl = st.clearance(Q)
    out["stats"] = stats_block(st, cl, Q)
    out["wall_s"] = time.time() - t0
    judge(out, name, cl, need, ctx)
    return out


def rest_crate(P):
    """the crate start pose projected onto its contact surface (the free state's placement constraint) -> pose7."""
    ctx = Ctx(P, "still", None, None, "Gc", graph="free")
    q = np.array(list(P["q_robot"]) + list(P["crate_pose"]), float)
    r = ctx.g.applyStateConstraints(ctx.state, q)
    ok, q2 = (r[0], np.array(r[1], float)) if isinstance(r, tuple) else (bool(r), q)
    if not ok:
        raise Refused("no_junction", "G1", "the crate start pose does not project onto its contact surface")
    return [float(v) for v in q2[-7:]]


def grasp_contexts(P, cpp):
    G, M = P["grasp"], P["margins"]
    body = [g for g in P["pairs"]["crate_geoms"] if g not in G["tabs"].values()]
    sw_move = {g: float(M["move"]) for g in P["pairs"]["crate_geoms"]}
    sw_still = {g: float(M["still"]) for g in body}
    return sw_move, sw_still


def sample_grasp(P, ctx2, cpp, k):
    """the grasp base pose B and the grasp junctions: per draw B (grasp.base_region around the start pose; first draw = the start pose):
    JG (both grasped at the rest crate pose), the leg JP..JG, JB (B + start arms), J1 at B; each valid in its part's scene.
    -> (dict(B, JG, legs, JB, J1), info) or (None, info)."""
    S, G = P["sampling"], P["grasp"]
    sw_move, sw_still = grasp_contexts(P, cpp)
    ctx_lift = Ctx(P, "still", None, "start", "Gs")                                      # both grasped, base not locked (P1's scene)
    ctx_reach = Ctx(P, "still", None, None, "Gr", graph="free", crate_lock=cpp, crate_swept=sw_still, keep_claw_crate=True)
    ctx_drive = Ctx(P, "move", None, None, "Gd", graph="free", crate_lock=cpp, crate_swept=sw_move, keep_claw_crate=True)
    rng = np.random.default_rng(int(P["seed"]) * 1000 + 9000 + k)
    # the hold-solver seeds first (USER 2026-11-28 "yes to 1": each cell's base pose with its hold as the guess), then the random draws
    free = P.get("base_solve") == "free"
    fixed = bool(P.get("fixed_base"))
    cand = [(c["base_pose"], c["seed_q"], "hold", c["offset"]) for c in G.get("hold_seeds", [])]
    if fixed:                                                          # the base does not move: the only base is the start pose
        free = False
        cand = [([float(v) for v in P["start_base_pose"]], None, "fixed", None) for _ in range(int(S["base_draws"]))]     # the start pose, base_draws times: each draw a new JG
    elif free:                                                           # backward solve (USER 2026-11-29): each guess starts a base + arm projection
        cand += [([float(v) for v in g_], None, "guess", None) for g_ in G["base_guesses"]]
    else:
        for off in draw_offsets(G["base_region"], int(S["base_draws"]), rng):
            cand.append((offset_pose(P["start_base_pose"], off), None, "random", [float(off[0]), float(off[1]), float(np.rad2deg(off[2]))]))
    draws = []
    for b, (B, gq, src, offr) in enumerate(cand):
        bq = base_q(B)
        rec = dict(draw=b, source=src, offset=offr)
        draws.append(rec)
        jg, ig = sample_junction(P, ctx_lift, "JG", 30_000 + b, bq=bq, tries=int(S["tries_per_base"]), guess_q=gq, free_base=free)
        rec["JG"] = {a: ig[a] for a in ("tries", "fails", "first_invalid") if a in ig}
        if jg is None:
            continue
        if free:                                                       # the base pose came out of the projection: everything after uses it
            guess, B = B, q_pose(jg)
            bq = [float(v) for v in jg[:4]]
            rec.update(guess=[float(v) for v in guess], base_pose=B, shift_m_deg=_shift(guess, B))
        jg[-7:] = cpp
        ok, rp = ctx_reach.valid(jg)
        if not ok:
            rec["fail"] = f"JG invalid in the reach scene: {rp[:160]}"
            continue
        legs, il = grasp_leg(P, ctx_lift, jg)                              # kinematics on the full q (no anchors in ctx_lift)
        rec["leg"] = il
        bent = False
        why = "no leg" if legs is None else None
        if legs is not None:
            bad = next((i for i, q in enumerate(legs) if not ctx_reach.valid(q)[0]), None)
            if bad is not None:
                why = f"leg config {bad} invalid: {ctx_reach.valid(legs[bad])[1][:160]}"
        if why is not None:                                                # USER 2026-11-29 "yes to 2": the leg may bend (G2 planned)
            jp, ip = pregrasp_q(P, ctx_lift, ctx_reach, jg, rng, int(S["tries_per_base"]))
            rec["bent_leg"] = dict(straight_fail=why, **ip)
            if jp is None:
                rec["fail"] = f"{why}; no pregrasp config for a bent leg"
                continue
            legs, bent = [jp, jg], True
            il = dict(bent=True, straight_fail=why, pregrasp_tries=ip["tries"])
        jb = jg.copy()
        for side in ("left", "right"):
            for i, j in enumerate(P["mapping"][side]):
                jb[j] = float(G["start_arms"][side][i])
        okd, rd = ctx_drive.valid(jb)
        okr, rr = ctx_reach.valid(jb)
        if not (okd and okr):
            rec["fail"] = f"JB invalid: {(rd if not okd else rr)[:160]}"
            continue
        P["_arm_guess"] = [float(v) for v in jg]
        j1, i1 = sample_junction(P, ctx2, "J1", 40_000 + b, bq=bq, tries=int(S["tries_per_base"]))
        rec["J1"] = {a: i1[a] for a in ("tries", "fails", "first_invalid") if a in i1}
        if j1 is None:
            continue
        st = Stats(ctx_reach)
        gap = st.clearance([ctx_reach.cq(jg)])["tab_own"][0]
        return dict(B=B, JG=jg, legs=legs, leg_info=il, bent=bent, JB=jb, J1=j1, own_tab_gap_m=float(gap)), dict(base_pose=B, offset=rec["offset"], draw=b, bent_leg=bent,
                                                                                      source=src, n_hold_seeds=len(G.get("hold_seeds", [])),
                                                                                      base_solve="free" if free else "locked",
                                                                                      shift_m_deg=rec.get("shift_m_deg"),
                                                                                      n_draws=b + 1, draws=draws[-5:], own_tab_gap_m=float(gap))
    return None, dict(n_draws=len(draws), n_hold_seeds=len(G.get("hold_seeds", [])), draws=draws, base_solve="free" if free else "locked")


OUTP = None


def _write_sol(sol, outp):
    """write solution.json atomically (temp file + rename): a killed worker never leaves a partial file."""
    import os
    tmp = f"{outp}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(sol, f)
    os.replace(tmp, outp)


def _arg(a, flag, default=None):
    return a[a.index(flag) + 1] if flag in a else default


def recheck(P, sol, timed, outp):
    """--recheck (USER 2026-11-29 "yes to 1"): the TIMED path (planners/hpp_plan, every control period, FULL q) of each part, judged by the same
    coal stats and the same needs as the planned path, in a scene rebuilt from the part's ctx_spec.  Writes {part: stats + ok + bad}; a part
    without ctx_spec / need is reported as not checked (ok None)."""
    res = dict(parts={}, stats_tol_m=STATS_TOL_M)
    for name, Q in timed.items():
        pt = sol.get("parts", {}).get(name) or {}
        spec, need = pt.get("ctx_spec"), (pt.get("stats") or {}).get("need_m")
        if spec is None or need is None:
            res["parts"][name] = dict(ok=None, why="solution has no ctx_spec / need_m for this part (planned before 11-29)")
            continue
        ctx = Ctx(P, **spec)
        Qc = np.array([ctx.cq(np.asarray(q, float)) for q in Q])
        st = Stats(ctx)
        cl = st.clearance(Qc)
        bad = {c: cl[c][:2] for c, m in need.items() if cl[c][1] is not None and cl[c][0] < m - STATS_TOL_M}
        res["parts"][name] = dict(ok=not bad, bad=bad, need_m=need, stats=stats_block(st, cl, Qc))
    res["ok"] = all(v["ok"] for v in res["parts"].values())
    _write_sol(res, outp)


def main():
    global OUTP
    a = sys.argv
    P = json.load(open(a[1]))
    outp = a[2]
    OUTP = outp
    if "--recheck" in a:
        recheck(P, json.load(open(_arg(a, "--solution"))), json.load(open(_arg(a, "--recheck"))), outp)
        return
    grasp_mode = P.get("mode") == "grasp"
    parts = _arg(a, "--parts", "G0,G1,G2,P1,P2,P3" if grasp_mode else "P1,P2,P3").split(",")
    if "--seed" in a:
        P["seed"] = int(_arg(a, "--seed"))
    jfile = _arg(a, "--junctions")
    sol = dict(seed=int(P["seed"]), parts={}, junctions={}, junction_q={}, requested_parts=parts)
    t_start = time.time()
    try:
        if grasp_mode:
            if jfile:
                raise Refused("error", "", "--junctions is not supported in grasp mode")
            cpp = rest_crate(P)
            sol["crate_pose_sim"], sol["crate_pose_rest"] = list(P["crate_pose"]), cpp
            P["crate_pose"] = cpp                                       # every later part starts from the rest pose on the contact surface
        start_q = np.array(list(P["q_robot"]) + list(P["crate_pose"]), float)
        bs = base_q(P["start_base_pose"])
        region = P["goal"].get("base_region")          # None: J2 and G at the route-end pose (the 11-27 behaviour)
        J = {}
        ctx2 = Ctx(P, "move", None, None, "P2") if grasp_mode or any(x in parts for x in ("P1", "P2", "P3")) else None   # grasp mode: J1 (lifted) needs it
        given = json.load(open(jfile))["junction_q"] if jfile else {}
        GJ = None
        if grasp_mode:
            GJ, ginfo = sample_grasp(P, ctx2, P["crate_pose"], 0)
            sol["junctions"]["grasp"] = ginfo
            if GJ is None:
                raise Refused("no_junction", "G1", f"grasp over {ginfo['n_draws']} base draws: {ginfo}")
            bs = base_q(GJ["B"])
            J["J1"] = GJ["J1"]
            sol["junctions"]["J1"] = dict(from_grasp_draw=ginfo["draw"])
            sol["junction_q"].update(J1=[float(v) for v in GJ["J1"]], JG=[float(v) for v in GJ["JG"]], JB=[float(v) for v in GJ["JB"]])
            sol["grasp_base_pose"] = GJ["B"]
        for kind, k, need in (("J1", 1, ("P1", "P2")), ("J2", 2, ("P2", "P3"))):
            if kind in J:
                continue
            if any(x in parts for x in need) or "--junctions-only" in a:
                if kind in given:
                    J[kind] = np.array(given[kind], float)
                    sol["junctions"][kind] = dict(from_file=jfile)
                    if kind == "J2" and "G" in given:
                        J["G"] = np.array(given["G"], float)
                elif kind == "J2" and (region is not None or P.get("base_solve") == "free" or P.get("fixed_base")):
                    ctxg = Ctx(P, "still", None, "goal", "P3g")
                    q, g, info = sample_goal_pair(P, ctx2, ctxg, k)
                    sol["junctions"]["J2"] = info
                    if q is None:
                        raise Refused("no_junction", "P3", f"J2+G over {info['n_draws']} base draws: {info}")
                    J["J2"], J["G"] = q, g
                    sol["junction_q"]["G"] = [float(v) for v in g]
                else:
                    q, info = sample_junction(P, ctx2, kind, k)
                    sol["junctions"][kind] = info
                    if q is None:
                        raise Refused("no_junction", need[0] if kind == "J1" else need[-1], f"{kind}: {info}")
                    J[kind] = q
                sol["junction_q"][kind] = [float(v) for v in J[kind]]
        if "--junctions-only" in a:
            sol["total_s"] = time.time() - t_start
            _write_sol(sol, outp)
            return
        if grasp_mode:
            sw_move, sw_still = grasp_contexts(P, P["crate_pose"])
            own = min(float(P["grasp"]["own_tab_min_m"]), GJ["own_tab_gap_m"])
            need_reach = dict(tab_other=float(P["margins"]["still"]), tab_own=own)
            if "G0" in parts:
                c0 = Ctx(P, "move", None, None, "G0", graph="free", crate_lock=P["crate_pose"], crate_swept=sw_move, keep_claw_crate=True)
                if P.get("fixed_base") or float(np.abs(start_q - GJ["JB"]).max()) < 1e-9:          # B = the start pose: the robot does not drive
                    mv = float(P["margins"]["move"])
                    sol["parts"]["G0"] = leg_part(P, "G0", c0, [start_q, start_q], dict(grown=mv, real=0.0, floor=0.0, robot_crate=0.0, self=0.0,
                                                                                         crate_grown=mv, tab_own=0.0, tab_other=0.0))
                    sol["parts"]["G0"].update(length_raw=0.0, length_short=0.0)
                else:
                    sol["parts"]["G0"] = plan_part(P, "G0", c0, start_q, GJ["JB"], 4)
                _write_sol(sol, outp)
            if "G1" in parts or "G2" in parts:
                c1 = Ctx(P, "still", bs, None, "G1", graph="free", crate_lock=P["crate_pose"], crate_swept=sw_still, keep_claw_crate=True)
                if "G1" in parts:
                    sol["parts"]["G1"] = plan_part(P, "G1", c1, GJ["JB"], GJ["legs"][0], 5, extra_need=need_reach)
                    _write_sol(sol, outp)
                if "G2" in parts and GJ["bent"]:                            # bent leg (USER 2026-11-29 "yes to 2"): planned JP -> JG, budget = G1's
                    P["budget_s"].setdefault("G2", P["budget_s"]["G1"])
                    sol["parts"]["G2"] = plan_part(P, "G2", c1, GJ["legs"][0], GJ["JG"], 6, extra_need=need_reach)
                    sol["parts"]["G2"]["budget_tag"] = "the G1 budget (USER 2026-11-28)"
                    sol["parts"]["G2"]["leg"] = GJ["leg_info"]
                    _write_sol(sol, outp)
                elif "G2" in parts:
                    sol["parts"]["G2"] = leg_part(P, "G2", c1, GJ["legs"], dict(grown=float(P["margins"]["still"]), real=0.0, floor=0.0,
                                                  robot_crate=0.0, self=0.0, crate_grown=float(P["margins"]["still"]), **need_reach))
                    sol["parts"]["G2"]["leg"] = GJ["leg_info"]                  # n_steps, max_err (the DLS residual, log6 norm)
                    _write_sol(sol, outp)
            start_q = GJ["JG"]
        res = {}
        bg = [float(v) for v in J["J2"][:4]] if "J2" in J else base_q(P["goal"]["base_pose"])   # P3 locks the base at J2's pose
        order = [("P1", "still", bs, "start", 1), ("P2", "move", None, None, 2), ("P3", "still", bg, "goal", 3)]
        for name, env, lock, rest, k in order:
            if name not in parts:
                continue
            if name == "P2" and P.get("fixed_base"):
                lock = bs                                                    # fixed base: P2 plans with the base anchored (ctx2 stays the sampling scene)
            ctx = ctx2 if (name == "P2" and lock is None) else Ctx(P, env, lock, rest, name)
            if name == "P1":
                qi, qg = start_q, J["J1"]
            elif name == "P2":
                qi, qg = J["J1"], J["J2"]
            else:
                G = J.get("G")
                if G is None:
                    G, info = sample_junction(P, ctx, "G", 3, bq=bg)
                    sol["junctions"]["G"] = info
                    if G is None:
                        raise Refused("no_junction", "P3", f"G: {info}")
                qi, qg = J["J2"], G
            sol["parts"][name] = plan_part(P, name, ctx, qi, qg, k)
            _write_sol(sol, outp)
            if name == "P3" and grasp_mode:
                sol["release_open"] = release_open(P, bg, qg)
        sol["total_s"] = time.time() - t_start
    except Refused as e:
        sol.update(refused=e.reason, part=e.part, detail=e.detail, refused_info=e.info, total_s=time.time() - t_start)
    except Exception as e:
        sol.update(refused="error", part="", detail=f"{e.__class__.__name__}: {e}\n{traceback.format_exc()[-1500:]}", total_s=time.time() - t_start)
    _write_sol(sol, outp)
    print(json.dumps({k: v for k, v in sol.items() if k not in ("parts", "junction_q")}), flush=True)


if __name__ == "__main__":
    main()
