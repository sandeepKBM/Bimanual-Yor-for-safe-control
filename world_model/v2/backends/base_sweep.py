"""backends/base_sweep.py -- MuJoCo side of the base-route planner (backends/base_route.py).  SIMULATION ONLY.   (table-behind D1, 11-09)

The stack core cannot import physics; base_route.py calls this backend (duck-typed, resolved by base_route.default_backend()).

  BACKEND.world_default(task)            default world of a table-behind task (TaskDef.world_ref / world_kw)
  BACKEND.supports(world)                {"counter": dict(top, x, y), "counter2": dict(top, x, y)}, world frame (backends/scenes/base_scene.support_tops_behind when it
                                         exists; else MODEL: counter 1 mirrored about scene.mirror_centre())
  BACKEND.start_pose(world)              (x, y, yaw) of the base rotation centre at the start (MODEL: scene.base_geometry, SwerveBase._yaw0)
  BACKEND.hold_q(world)                  {side: q (7,)} claw hold pose of the carry (nyu_hold.hold_pose of the world: claws on its tabs; what compile._inputs uses)
  BACKEND.sweep(world, poses, q_hold, obj_off, clearance_min, load_rides=True, q_per_pose=None, claw_frac=None)
                                         swept clearance of a base route: -> dict(min_dist, worst, by_segment, n_poses, clearance_min, ...).  load_rides=False: the load stays on its
                                         support as an obstacle (before the grasp); q_per_pose: one arm configuration per pose (arm-path clearance)

sweep() is a KINEMATIC copy of the two-table swerve scene (a CarryEpisode is built once per world and its qpos copied): for every pose of the base rotation
centre along the route the whole free-joint tree of the base (arms included, arm joints at q_hold) and every other free body (tray, mugs, crate, contents, lid)
is moved rigidly by the SE(2) displacement start -> pose (the object is welded to the claws: ASSUMED A4, arms hold still during base moves); the load starts
at its hold pose + obj_off.  Distance = the convex-hull distance of robots/nero_arm/clearance.py (exact GJK; mj_geomDistance returns 0.0 for separated mesh / box pairs in this repo, clearance._dist docstring, and again
here at the start pose) of
    group "robot": every collidable robot geom (base, torso, arms, grippers, wheels)  vs  every world geom except the floor
    group "load" : every collidable geom of the carried bodies (tray, mugs, crate, ...)  vs  every world geom except the floor
Robot-vs-load pairs are the grasp and are not checked.  Wheel steer angles stay at the start values (the wheels only touch the floor; wheel-vs-counter
is covered by the swept base body).  Not modelled: path-tracking error (no MEASURED margin exists yet: the caller passes the margin it has, 0 otherwise).
"""
from __future__ import annotations

import json

import numpy as np
import mujoco

from world_model.v2.nero import adapters as NA
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import gripper as G
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends import swerve_episode as SM
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.robots.nero_arm.clearance import CLEARANCE_MIN          # 5 mm, ASSUMED (clearance.py)
from world_model.v2.robots.nero_arm.arm_track_card import travel_pair_margin as _arm_track_travel_pair_margin
ARM_TRACK_PAIR_MARGIN = _arm_track_travel_pair_margin()   # MEASURED nero/results/arm_track_2026-11-21/CARD.json (per arm geom, travel leg, max over n); None until installed
from world_model.v2.robots.nero_arm.arm_track_card import final_pair_margin as _arm_track_final_pair_margin
ARM_TRACK_FINAL_PAIR_MARGIN = _arm_track_final_pair_margin()   # MEASURED, same card, FINAL leg; None until installed
from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.core import tasks as TK

DMAX = 0.10               # m: smallest distance cut-off (= clearance._DMAX); a sweep raises it with cutoff() when its threshold needs more
CUTOFF_PAD = 0.01         # m, ASSUMED (a chosen pad; any value > 0 keeps the cut-off above the threshold): how far above the threshold (plus margins) the cut-off sits
_EP = {}                  # world repr -> CarryEpisode (built once, ~6 s)


def world_default(task):
    from world_model.v2.backends import contents_specs as CS
    return CS.build_world(task)


def _episode(world):
    k = repr(world)
    if k not in _EP:
        from world_model.v2.backends.carry import nyu_hold as NH
        from world_model.v2.backends.carry import envelope as E
        try:
            hq = None                                                  # claws on the world's tabs
            if tuple(getattr(world, "base_dpose", (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0):
                raise NH.GraspUnreachable("planning world with a moved base: the episode is only a geometry carrier")     # no hold solve for it (the grasp is solved by hold_q)
            NH.hold_pose(world)
        except NH.GraspUnreachable:      # geometry queries (start_pose, object_box, goal) never read the arms; sweep() takes hold_q(world) itself and raises
            cap = json.loads(E.CAP_FILE.read_text())["pot"]["q"]["W0_liftoff"]
            hq = {s: cap[s] for s in C.SIDES}
        try:
            _EP[k] = SM.make_ep(world, hold_q=hq)
        except NH.GraspUnreachable:                  # 11-20 (world 34): the episode's own hold solve refused although the probe above did not (a cached / different path): geometry queries never read the arms either
            cap = json.loads(E.CAP_FILE.read_text())["pot"]["q"]["W0_liftoff"]
            _EP[k] = SM.make_ep(world, hold_q={s: cap[s] for s in C.SIDES})
        mujoco.mj_forward(_EP[k].m, _EP[k].d)
    return _EP[k]


def supports(world):
    """MODEL: counter and counter2 (top height, xy extents) in the world frame.  counter2 = counter point-mirrored about scene.mirror_centre() (same height)."""
    f = getattr(BS, "support_tops_behind", None)
    if f is not None:
        return f(world)
    tops = SC.support_tops(world)
    c1 = tops["counter"]
    ctr = BS.mirror_centre()
    (x0, x1), (y0, y1) = c1["x"], c1["y"]
    a, b = BS.mirror(np.array([x0, y0]), ctr), BS.mirror(np.array([x1, y1]), ctr)
    return {"counter": dict(top=float(c1["top"]), x=(float(x0), float(x1)), y=(float(y0), float(y1))),
            "counter2": dict(top=float(c1["top"]), x=(float(min(a[0], b[0])), float(max(a[0], b[0]))), y=(float(min(a[1], b[1])), float(max(a[1], b[1]))))}


def _dpose(world):
    """the world's base offset from the scene's nominal base pose (dx m, dy m, dyaw rad) (Common.base_dpose; (0, 0, 0) = nominal)."""
    dx, dy, dyaw = (float(v) for v in getattr(world, "base_dpose", (0.0, 0.0, 0.0)))
    return dx, dy, float(np.radians(dyaw))


def start_pose(world):
    """(x, y, yaw) of the base rotation centre at the start of `world`: the nominal centre plus the world's base_dpose (after a pre-grasp base_move the planning world's start pose
    IS the commanded end pose); the yaw is read from the compiled (moved) model."""
    c, _ = BS.base_geometry()
    dx, dy, dyaw = _dpose(world)
    w0 = __import__("dataclasses").replace(world, base_dpose=(0.0, 0.0, 0.0)) if (dx, dy, dyaw) != (0.0, 0.0, 0.0) else world
    ep = _episode(w0)                                            # the yaw of the scene itself; the model of a turned base is not read (its settled yaw drifts when the turn touches the scene)
    sb = SW.SwerveBase(ep.m, ep.d)
    return (float(c[0]) + dx, float(c[1]) + dy, float(sb._yaw0) + dyaw)


def hold_q(world=None, grasp=None):
    """{side: q (7,)} claw hold pose of `world` (nyu_hold.hold_pose; 11-19: claws on the RUN world's tabs, not the nominal capture).  grasp = None | stack.types.GraspSpec | dict
    (side / roll_deg / pitch_deg).  A world with a base_dpose (the planning world after a pre-grasp base_move) is solved as the NOMINAL world with base_pose = its base_dpose, so the
    base geoms are in the clearance check (nyu_hold.solve base_pose; the model is the same as the dpose world's)."""
    from dataclasses import replace
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends.scenes import contents as SC
    w = world if world is not None else SC.TrayWorld()
    dp = tuple(float(v) for v in getattr(w, "base_dpose", (0.0, 0.0, 0.0)))
    if dp != (0.0, 0.0, 0.0):
        return NH.hold_pose(replace(w, base_dpose=(0.0, 0.0, 0.0)), grasp=grasp, base_pose=dp)
    return NH.hold_pose(w, grasp=grasp) if grasp is not None else NH.hold_pose(w)


def hold_guess(world, task, grasp_plan=None):
    """({side: q (7,)} | None, source text): an arm guess for a planner that solves the grasp itself (HPP: base and arms together).  It is a starting point only, so it never refuses a world: with the plan's
    grasp choices (grasp_plan = dict(base_pose [x, y, yaw] world | None, side, roll_deg); 2026-12-15) first the hold pose of THAT grasp at the plan's base pose, then the world's own hold pose at its start
    base, else the hold pose of the task's nominal world, else None (the planner draws its own guesses)."""
    from dataclasses import replace
    from world_model.v2.backends.carry import nyu_hold as NH
    why0 = ""
    if grasp_plan:
        g = dict(side=grasp_plan.get("side") or "same", roll_deg=grasp_plan.get("roll_deg"))
        bp = grasp_plan.get("base_pose")
        w = world
        if bp is not None:
            p0 = start_pose(replace(world, base_dpose=(0.0, 0.0, 0.0)))
            w = replace(world, base_dpose=(float(bp[0] - p0[0]), float(bp[1] - p0[1]), float((np.degrees(bp[2] - p0[2]) + 180.0) % 360.0 - 180.0)))
        if bp is not None or g["side"] != "same" or g["roll_deg"] is not None:
            try:
                return hold_q(w, g), "hold pose of the plan's grasp (side / roll_deg) at the plan's base pose"
            except NH.GraspUnreachable as e:
                why0 = f"the plan's grasp has no hold pose ({str(e)[:100]}); "
    try:
        return hold_q(world), why0 + "hold pose of this world at its start base"
    except NH.GraspUnreachable as e:
        why = str(e)[:160]
    try:
        return hold_q(world_default(task)), why0 + f"hold pose of the nominal {task} world (this world has none at its start base: {why})"
    except NH.GraspUnreachable:
        return None, why0 + f"none (no hold pose at the start base in this world or the nominal {task} world: {why})"


def compose(world):
    """compiled two-table swerve model of the world (the arms' SRS constants are read from it)."""
    return BS.compose(world)


def place_pose_xy(world):
    return [float(x) for x in BS.place_pose_xy(world)]


def goal(world):
    """MODEL (truth of the sim scene; a measured geometry set answers the same call later).  The goal of the table-behind task in the world frame:
    dict(goal_xy = obj reference xy at the plan end (scene.place_pose_xy), heading = base yaw at the route end (faces the goal support; the support's yaw is followed),
    retreat_m (first route segment, ASSUMED scene constant), support = goal support name)."""
    gxy = np.asarray(BS.place_pose_xy(world), float)
    yaw0 = start_pose(world)[2] - _dpose(world)[2]               # the SCENE's base yaw: the goal heading does not depend on a pre-grasp turn (11-20 B3)
    return dict(goal_xy=[float(gxy[0]), float(gxy[1])], heading=float(yaw0 + np.pi + float(world.c2_yaw)), retreat_m=float(BS.RETREAT_M), support="counter2")


def object_box(world):
    """MODEL: the carried object at the start: dict(xy, yaw, half=(hx, hy, hz)) (crate: world.box_outer; tray: objects.TRAY lx, ly)."""
    bo = getattr(world, "box_outer", None)
    if bo is None:
        from world_model.v2.core.worlds import objects as OB
        # tray height = the highest point of the loaded tray above the counter (11-20 user: the rim and the mug tops count).  MODEL: scenes.TrayWorld: the base plate (base_t) carries the
        # rim (rim_h above it) and the mugs (cup_H tall, standing on the plate): base_t + max(rim_h, cup_H if any mug).
        tw = world if hasattr(world, "base_t") else None
        bt, rh, ch = (tw.base_t, tw.rim_h, tw.cup_H) if tw is not None else (0.008, OB.TRAY["rim_h"], OB.CUP["H"])
        nc = getattr(world, "n_cups", 1)
        bo = (OB.TRAY["lx"], OB.TRAY["ly"], float(bt) + max(float(rh), float(ch) if nc else 0.0))
    return dict(xy=[float(world.obj_xy[0]), float(world.obj_xy[1])], yaw=float(getattr(world, "obj_yaw", 0.0)), half=tuple(float(v) / 2 for v in bo))


def required_end_pose(world, off_xy=(0.0, 0.0)):
    """MODEL: the base pose (x, y, yaw) at the end of the route such that the carried object (base-frame offset off_xy from its start xy, welded) stands at goal()['goal_xy']:
    c_e = goal - R(dl) (obj_xy + off - c0), dl = heading - start yaw."""
    g = goal(world)
    c0 = np.asarray(start_pose(world)[:2], float)
    dl = g["heading"] - start_pose(world)[2]
    R = np.array([[np.cos(dl), -np.sin(dl)], [np.sin(dl), np.cos(dl)]])
    ce = np.asarray(g["goal_xy"], float) - R @ (np.asarray(world.obj_xy, float)[:2] + np.asarray(off_xy, float) - c0)
    return (float(ce[0]), float(ce[1]), float(g["heading"]))


def support_geo(world, goal_support):
    """MODEL: what checks/support.support_row needs for the goal support of a table-behind task: the oriented support top (yaw, centre, half), the object's yaw in the world at the
    goal (start yaw + the base turn) and its footprint (the drawn crate).  None entries when the world has no such field."""
    sup = supports(world)[goal_support]
    g = goal(world)
    ob = object_box(world)
    return dict(sup_yaw=float(sup.get("yaw", 0.0)), sup_centre=sup.get("centre"), sup_half=sup.get("half"),
                obj_yaw=float((ob["yaw"] + (g["heading"] - start_pose(world)[2]) + np.pi) % (2 * np.pi) - np.pi),      # wrapped to [-pi, pi), NOT folded mod pi: the COM offset turns with it
                footprint=(2 * ob["half"][0], 2 * ob["half"][1]) if hasattr(world, "box_outer") else None)


# ------------------------------------------------------------------------------------------------------------------------------ the bounds calls (M2/M3, 11-20)
# The truth backend answers every bounds call DEGENERATE (lo == hi, half-widths 0): a row that takes interval bounds then computes exactly its point number.  The set backend
# (backends/geom_world.py) answers the same calls with the measured intervals.
def start_support(world):
    """MODEL: the start support (counter 1) of the world: dict(top, x, y) (= contents.scenes.support_tops(world)["counter"]; Rule 1's start landing reads it here)."""
    return SC.support_tops(world)["counter"]


def start_dest(world):
    """the object reference xy at the start (Rule 1's start landing destination: payload_envelope.o_ref of the world)."""
    from world_model.v2.backends import payload_envelope as PE
    return np.asarray(PE.o_ref(world), float)[:2]


def start_geo(world):
    """None: the truth backend's start landing is the axis-aligned point row (support_row without geo); the set backend returns the oriented geo with bounds."""
    return None


def load_margin(world):
    """MODEL [m]: how far the carried crate can sit from its point pose in the set (position half-widths + the yaw swept at the crate's half diagonal).  0 for the truth backend."""
    return 0.0


def geo_bounds(world):
    """BOUNDS of the scene facts the closed-form rows read: dict(supports={key: dict(top=(lo, hi), centre, centre_hw, half_lo, yaw, yaw_hw)},
    crate=dict(size_lo, size_hi, pos_hw, yaw, yaw_hw)).  Truth: degenerate (every half-width 0, lo == hi == the point value)."""
    sup = supports(world)
    out = {}
    for k, v in sup.items():
        (x0, x1), (y0, y1) = v["x"], v["y"]
        cen = v.get("centre") or (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        half = v.get("half") or (0.5 * (x1 - x0), 0.5 * (y1 - y0))
        out[k] = dict(top=(float(v["top"]), float(v["top"])), centre=(float(cen[0]), float(cen[1])), centre_hw=(0.0, 0.0), half_lo=(float(half[0]), float(half[1])),
                      yaw=float(v.get("yaw", 0.0)), yaw_hw=0.0)
    ob = object_box(world)
    size = tuple(2.0 * float(h) for h in ob["half"])
    return dict(supports=out, crate=dict(size_lo=size, size_hi=size, pos_hw=(0.0, 0.0), z_hw=0.0, yaw=float(ob["yaw"]), yaw_hw=0.0), tag="truth backend: degenerate bounds (point values)")


def _qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def _dist(m, d, a, b, dmax=DMAX, unverified=None):
    """distance of two geoms [m] (capped at dmax): the convex-hull GJK (robots/nero_arm/clearance._dist); a geom type without a hull (sphere / capsule) takes MuJoCo's mj_geomDistance instead
    (MODEL, compared with the analytic distance in tests/fast/test_cert_fail_closed.py).  `unverified` (a set, when given) receives (a, b) of every pair that took that branch."""
    try:
        return float(CL._dist(m, d, a, b, dmax))
    except NotImplementedError:
        if unverified is not None:
            unverified.add((int(a), int(b)))
        return float(mujoco.mj_geomDistance(m, d, a, b, dmax, np.zeros(6)))


GJK_MAXIT = 60            # GJK iteration cap (MODEL: the converged distance is exact; an unconverged |v| is replaced by the separating-direction lower bound, _dist_n)
_FACETS = {}


def _facet_normals(m, g):
    """unit outward facet normals of the collision hull of geom g in its own frame (K, 3), deduplicated; cached per (model, geom).  A box: its 6 face normals."""
    per = _FACETS.setdefault(m, {})
    if g not in per:
        P, _ = CL._hull_pts(m, g)
        from scipy.spatial import ConvexHull
        try:
            N = ConvexHull(P).equations[:, :3]
        except Exception:                                                     # degenerate (flat) point set: no facet normals; the callers still have the witness normal and e_z
            N = np.zeros((0, 3))
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12) if len(N) else N
        per[g] = np.unique(np.round(N, 6), axis=0) if len(N) else N
    return per[g]


def _dist_n(m, d, a, b, dmax=DMAX, unverified=None, dirs=False):
    """(distance [m] capped at dmax, h = |n_h|, gz[, (gaps (K,), hs (K,))]): as _dist, plus gz = the VERTICAL gap of the two hulls [m] (>= 0; 0 when their z ranges overlap): a horizontal shift of the robot cannot change it, so dist(A + delta, B) >= g
    horizontal delta (MODEL, exact: the two z ranges stay apart).  The tube uses it as a second separating direction u = +-e_z (|u_h| = 0) beside the witness normal.  Also: with the horizontal part h of the unit normal robot -
    Minkowski difference, n = -v / |v|).  A penetrating / touching pair (distance <= 2e-5, the normal is not defined by the witness points) gets h = 1.0 (its radius is then d - c - e_arm: <= 0 or tiny).  A geom type
    without a hull takes mj_geomDistance's fromto segment.
    dirs=True (review F4, 2026-12-15) adds the candidate separating directions of the two hulls: for every facet normal u of A or of B (world frame, both signs) the SUPPORT gap gap_u = min_{a in A} u.a - max_{b in B} u.b > 0 and
    h_u = |u_h| (arrays, gap_u <= dist).  Each (gap_u, h_u) is a valid tube row on its own: a horizontal shift delta of the robot moves every u.a by at most |u_h||delta|, so the hulls stay separated by G while |delta| <= (gap_u - G) / h_u
    (MODEL, exact; same argument as the e_z row, which is the case u = e_z, h_u = 0).  The sweep takes the best row at the reference clearance; the witness normal alone can be diagonal at an edge while a flat face of the robot
    (a tilted plate over a top edge) separates along a near-vertical normal."""
    try:
        Pa, ra = CL._hull_pts(m, a)
        Pb, rb = CL._hull_pts(m, b)
    except NotImplementedError:
        ft = np.zeros(6)
        if unverified is not None:
            unverified.add((int(a), int(b)))
        dist = float(mujoco.mj_geomDistance(m, d, a, b, dmax, ft))
        nv = ft[3:] - ft[:3]
        out = (dist, (float(np.hypot(nv[0], nv[1]) / np.linalg.norm(nv)) if np.linalg.norm(nv) > 1e-12 else 1.0), 0.0)
        return out + ((np.zeros(0), np.zeros(0)),) if dirs else out
    none_ = ((np.zeros(0), np.zeros(0)),) if dirs else ()
    if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) > ra + rb + dmax:
        return (dmax, 1.0, 0.0) + none_
    from world_model.v2.robots.nero_arm.gjk_numba import gjk_vec
    Wa = Pa @ d.geom_xmat[a].reshape(3, 3).T + d.geom_xpos[a]
    Wb = Pb @ d.geom_xmat[b].reshape(3, 3).T + d.geom_xpos[b]
    v = np.asarray(gjk_vec(np.ascontiguousarray(Wa, dtype=np.float64), np.ascontiguousarray(Wb, dtype=np.float64), 1e-10, GJK_MAXIT), float)
    dist = float(np.linalg.norm(v))
    if dist > 0.0:                                                            # review F7 2026-12-15, fail closed: |v| is an UPPER bound of the distance (v lies in the Minkowski difference) and an unconverged run (maxit) overstates it;
        lb = float(((Wa @ v).min() - (Wb @ v).max()) / dist)                  # the separating-direction gap along v is a valid LOWER bound (every a - b has (a - b).v >= min a.v - max b.v), exact at convergence: take it when smaller (0 when negative)
        dist = min(dist, max(lb, 0.0))
    gz = max(0.0, float(Wa[:, 2].min() - Wb[:, 2].max()), float(Wb[:, 2].min() - Wa[:, 2].max()))
    if dist > 2e-5:
        out = (min(dist, dmax), float(np.hypot(v[0], v[1]) / dist), min(gz, dmax))
        if not dirs:
            return out
        Na = _facet_normals(m, a) @ d.geom_xmat[a].reshape(3, 3).T
        Nb = _facet_normals(m, b) @ d.geom_xmat[b].reshape(3, 3).T
        U = np.vstack([Na, Nb, [[0.0, 0.0, 1.0]]])                            # + e_z (the hull gap gz, h = 0)
        U = np.vstack([U, -U])
        gap = (Wa @ U.T).min(axis=0) - (Wb @ U.T).max(axis=0)
        k = gap > 0.0
        return out + ((np.minimum(gap[k], dmax), np.hypot(U[k, 0], U[k, 1])),)
    return (float(CL._dist(m, d, a, b, dmax)), 1.0, 0.0) + none_


def _joint_levers(m, d, ep, side, robot_g, load_g):
    """(7,) MODEL [m]: for each joint of the arm `side` the largest distance from the joint's axis (a line) to any hull vertex of the geoms DISTAL to it: the geoms of the joint's body subtree (claw included) and the
    carried load geoms.  A rotation dq of that joint moves every distal point by <= lever * |dq| (any direction)."""
    from world_model.v2.robots.yor_base import clearance_probe as CP
    out = np.zeros(7)
    adr = np.asarray(ep.addr[side])
    jids = [int(np.where(m.jnt_qposadr == a)[0][0]) for a in adr]
    parent = m.body_parentid
    for k, j in enumerate(jids):
        root = int(m.jnt_bodyid[j])
        sub = [g for g in robot_g if _in_subtree(parent, int(m.geom_bodyid[g]), root)] + list(load_g)
        ax, an = np.asarray(d.xaxis[j], float), np.asarray(d.xanchor[j], float)
        best = 0.0
        for g in sub:
            W = CP.geom_world_pts(m, d, g) - an
            perp = W - np.outer(W @ ax, ax)
            best = max(best, float(np.linalg.norm(perp, axis=1).max()))
        out[k] = best
    return out


def _in_subtree(parent, body, root):
    while body > 0:
        if body == root:
            return True
        body = int(parent[body])
    return False


def cutoff(clearance_min, load_margin=0.0, pair_margin_max=0.0):
    """the distance cut-off of one sweep [m]: DMAX, or more when the pass threshold needs it.  MODEL: a pair is skipped or capped only when its distance,
    minus every margin it can carry, still clears clearance_min by CUTOFF_PAD; so a capped or skipped pair can never decide `ok` either way."""
    return max(DMAX, float(clearance_min) + float(load_margin or 0.0) + float(pair_margin_max or 0.0) + CUTOFF_PAD)


def sweep(world, poses, q_hold=None, obj_off=(0.0, 0.0, 0.0), clearance_min=CLEARANCE_MIN, load_rides=True, q_per_pose=None, claw_frac=None, load_margin=0.0, skip_pair=None, pair_margin=None, load_pose_per_pose=None, want_lever=False, want_pairs=False, vertical_ref=None):
    """poses: [(seg_index, x, y, yaw), ...] of the base rotation centre (world frame); the first pose is the start pose.
    skip_pair(m, g1, g2) -> bool (11-20, grasp rows): geom pairs left out of the minimum (the caller names them; e.g. a claw vs the tab it is about to grasp, which touches by design).  The
    object's contact with its own start support is never a pair here with load_rides=False (the load is a world geom, only robot-vs-world pairs are formed).
    load_rides=False (before the grasp): the carried bodies (crate, contents, ...) stay where they stand and are OBSTACLES like the world geoms (robot geoms vs them are checked);
    obj_off is then unused.  claw_frac: opening fraction of both claws (1 = fully open, gripper.set_opening) in place of the episode's hold opening; None = unchanged.  q_per_pose: optional list (one per pose) of {side: q (7,)} arm configurations, in place of the single q_hold (arm-path clearance at a fixed base).
    pair_margin(geom_name) -> [m] (11-21, MEASURED arm path deviation): subtracted from the distance of every pair whose first geom is the named arm geom (so a pair must clear by clearance_min + its geom's deviation).
    load_margin: [m] subtracted from every distance of the group "load" (the carried crate can sit up to this far from its point pose: set backend, M3; 0 = unchanged).
    load_pose_per_pose (STELA tube, 2026-12-15): optional list (one per pose) of the PLANNED primary-load pose in the world frame (x, y, z, qx, qy, qz, qw: HPP's crate entries of the part's waypoint); with load_rides the load is
    then placed there (not rigidly with the base from its rest pose: the plan lifts it 5-17 cm and the arms move); every other free load body (the contents) keeps its REST pose relative to the primary.  obj_off is unused then.
    want_lever: also return lever_m = the largest planar distance from (x, y) of any hull vertex of a robot geom (and, riding, a load geom) over the poses (MODEL RHO_MAX of the tube rows).
    want_lever also returns joint_levers = {side: (7,)} = the largest distance from each arm joint axis to any hull vertex DISTAL to it (the joint's body subtree incl. the claw, and the riding load), over the poses (MODEL,
    sampled over the given poses: the Lipschitz constant of any distal point in that joint's angle).
    vertical_ref = (G, h_floor) [m, -] (want_pairs only; USER 2026-12-15 sideways grow; review F4: every facet-normal row of _dist_n(dirs=True), not only e_z): a pair is reported with the (gap_u, |u_h|) of the best separating direction u instead of (witness d, |n_h|) when that gives the larger pair radius
    (d - G) / max(h, h_floor) at the reference clearance G: a horizontal base shift cannot close a vertical gap, so the radius from the direction u = e_z is valid (MODEL, exact: dist >= gz).  None = the witness normal only.
    want_pairs: also return pairs = {seg: [(d, h, robot geom, world geom), ...]}: every evaluated pair's adjusted distance and h = |n_h|, the horizontal part of the unit normal robot -> obstacle at the witness points
    (1.0 for a penetrating pair); tube radius per pair = (d - c - e_arm) / max(h, floor) (planners/hpp_plan).
    -> dict(min_dist, worst=dict(seg, pose, group, pair, dist), by_segment {seg: min}, n_poses, n_pairs, clearance_min, ok[, lever_m, joint_levers, pairs])."""
    qh = q_hold if q_hold is not None else hold_q(world)         # raises nyu_hold.GraspUnreachable when the hold pose cannot be solved; the pot-capture arm pose of _episode is a geometry carrier only, never a hold
    ep = _episode(world)
    m = ep.m
    d = mujoco.MjData(m)
    d.qpos[:] = ep.d.qpos
    for s in C.SIDES:
        d.qpos[ep.addr[s]] = np.asarray(qh[s], float)
        if claw_frac is not None:
            G.set_opening(m, d, s, float(claw_frac))
    base_b = m.body("base").id
    root = m.body_rootid[base_b]
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    base_j = [j for j in free if m.jnt_bodyid[j] == base_b][0]
    load_j = [j for j in free if j != base_j]
    c0 = np.array(start_pose(world)[:2], float)                  # centre of the compiled (moved by base_dpose) base: the rotation centre of the SE(2) displacements below
    yaw0 = SW.SwerveBase(m, ep.d)._yaw0
    ox = np.array(obj_off, float)
    R0 = np.array([[np.cos(yaw0), -np.sin(yaw0), 0.0], [np.sin(yaw0), np.cos(yaw0), 0.0], [0.0, 0.0, 1.0]])
    q_ref = d.qpos.copy()
    for j in load_j:                                              # load at its hold pose + the offset (start frame -> world through yaw0)
        a = m.jnt_qposadr[j]
        q_ref[a:a + 3] += R0 @ ox
    prim_j = None
    if load_pose_per_pose is not None and load_rides:
        if len(load_pose_per_pose) != len(poses):
            raise ValueError("sweep: load_pose_per_pose needs one load pose per pose")
        prim = [j for j in load_j if int(m.jnt_bodyid[j]) == int(ep.obj)]
        if not prim:
            raise ValueError("sweep: the episode's object has no free joint (load_pose_per_pose)")
        prim_j = prim[0]
        ap = m.jnt_qposadr[prim_j]
        rest_p, rest_q = q_ref[ap:ap + 3].copy(), q_ref[ap + 3:ap + 7].copy()
        rest_qi = np.zeros(4)
        mujoco.mju_negQuat(rest_qi, rest_q)
        rel = {}                                                  # the other load bodies, in the primary's REST frame
        for j in load_j:
            if j == prim_j:
                continue
            a = m.jnt_qposadr[j]
            dp, rp, rq = q_ref[a:a + 3] - rest_p, np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(rp, dp, rest_qi)
            mujoco.mju_mulQuat(rq, rest_qi, q_ref[a + 3:a + 7])
            rel[j] = (rp, rq)
    valid = lambda g: bool(m.geom_contype[g] | m.geom_conaffinity[g])
    world_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and valid(g) and m.geom(g).name != "floor"]
    load_roots = {int(m.jnt_bodyid[j]) for j in load_j}
    robot_g = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and valid(g)]
    load_g = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) in load_roots and valid(g)]
    load_set = set()
    if load_rides:
        groups = (("robot", robot_g), ("load", load_g))
    else:                                                          # the load stays put: an obstacle for the robot; it is not moved by the displacement below
        world_g = world_g + load_g
        load_set = set(load_g)                                     # robot-vs-load pairs below carry the load margin as well (G2: the load sits anywhere in the set)
        groups = (("robot", robot_g),)
        load_j = []
        q_ref = d.qpos.copy()
    gname = lambda g: m.geom(g).name or (m.body(m.geom_bodyid[g]).name + "/geom")
    rad = {}
    for g in robot_g + load_g + world_g:
        try:
            rad[g] = float(CL._hull_pts(m, g)[1])
        except NotImplementedError:
            pass
    pm_max = max((float(pair_margin(m.geom(g).name or "")) for g in robot_g + load_g), default=0.0) if pair_margin is not None else 0.0
    dmax = cutoff(clearance_min, load_margin, max(pm_max, 0.0))
    best = dict(dist=dmax)
    lever_m, jlev, pair_lists = 0.0, {sd: np.zeros(7) for sd in C.SIDES}, {}
    by_seg, n_pairs = {}, 0
    unverified = set()                                            # pairs distanced by mj_geomDistance (no hull): reported in the result
    if q_per_pose is not None and len(q_per_pose) != len(poses):
        raise ValueError("sweep: q_per_pose needs one arm configuration per pose")
    for ip, (seg, x, y, yaw) in enumerate(poses):
        dl = yaw - yaw0
        R = np.array([[np.cos(dl), -np.sin(dl), 0.0], [np.sin(dl), np.cos(dl), 0.0], [0.0, 0.0, 1.0]])
        t = np.array([x - c0[0], y - c0[1], 0.0])
        d.qpos[:] = q_ref
        if q_per_pose is not None:
            for s_ in C.SIDES:
                d.qpos[ep.addr[s_]] = np.asarray(q_per_pose[ip][s_], float)
        if prim_j is not None:
            lp = np.asarray(load_pose_per_pose[ip], float)
            pq = np.array([lp[6], lp[3], lp[4], lp[5]])           # HPP xyzw -> MuJoCo wxyz
            pq /= np.linalg.norm(pq)
            a = m.jnt_qposadr[prim_j]
            d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = lp[:3], pq
            for j, (rp, rq) in rel.items():
                a = m.jnt_qposadr[j]
                wp, wq = np.zeros(3), np.zeros(4)
                mujoco.mju_rotVecQuat(wp, rp, pq)
                mujoco.mju_mulQuat(wq, pq, rq)
                d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = lp[:3] + wp, wq
        for j in [base_j] + (load_j if prim_j is None else []):
            a = m.jnt_qposadr[j]
            p = q_ref[a:a + 3].copy()
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, _qz(dl), q_ref[a + 3:a + 7])
            pn = np.array([c0[0], c0[1], 0.0]) + R @ (p - np.array([c0[0], c0[1], 0.0])) + t
            d.qpos[a:a + 3] = pn
            d.qpos[a + 3:a + 7] = q
        mujoco.mj_kinematics(m, d)
        if want_lever:
            from world_model.v2.robots.yor_base import clearance_probe as CP
            lever_m = max(lever_m, CP.rho_max(m, d, robot_g + (load_g if load_rides else []), (x, y)))
            for sd in C.SIDES:
                jlev[sd] = np.maximum(jlev[sd], _joint_levers(m, d, ep, sd, robot_g, load_g if load_rides else []))
        for grp, gl in groups:
            for g1 in gl:
                for g2 in world_g:
                    if skip_pair is not None and skip_pair(m, g1, g2):
                        continue
                    if g1 in rad and g2 in rad and np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2]) - rad[g1] - rad[g2] > dmax:
                        continue                                  # all hull points lie within rad of the geom origin: no pair closer than dmax (margins included in dmax)
                    n_pairs += 1
                    if want_pairs:
                        if vertical_ref is not None:
                            dist, hn, gz, (gaps_u, hs_u) = _dist_n(m, d, g1, g2, dmax, unverified, dirs=True)
                        else:
                            dist, hn, gz = _dist_n(m, d, g1, g2, dmax, unverified)
                            gaps_u = hs_u = None
                    else:
                        dist = _dist(m, d, g1, g2, dmax, unverified)
                    if load_margin and (grp == "load" or g2 in load_set):      # MODEL: the crate may sit up to load_margin from its point pose, whether it rides or stands (load_rides=False)
                        dist -= load_margin
                    if pair_margin is not None:
                        dist -= float(pair_margin(m.geom(g1).name or ""))
                    if want_pairs:
                        dp, hp = float(dist), float(hn)
                        if vertical_ref is not None and gaps_u is not None and len(gaps_u):     # the tube's extra separating directions (_dist_n dirs): pick the larger pair radius (x / max(h, floor)) at the reference clearance G
                            G_, hf_ = float(vertical_ref[0]), float(vertical_ref[1])
                            sub_ = (float(load_margin) if load_margin and (grp == "load" or g2 in load_set) else 0.0) + (float(pair_margin(m.geom(g1).name or "")) if pair_margin is not None else 0.0)
                            rr_ = (gaps_u - sub_ - G_) / np.maximum(hs_u, hf_)
                            k_ = int(np.argmax(rr_))
                            if gaps_u[k_] - sub_ > G_ and rr_[k_] > (dp - G_) / max(hp, hf_):
                                dp, hp = float(gaps_u[k_] - sub_), float(hs_u[k_])
                        pair_lists.setdefault(seg, []).append((dp, hp, gname(g1), gname(g2)))
                    if dist < by_seg.get(seg, dmax):
                        by_seg[seg] = float(dist)
                    if dist < best["dist"]:
                        best = dict(dist=float(dist), seg=int(seg), pose=[float(x), float(y), float(yaw)], group=grp, pair=[gname(g1), gname(g2)])
    md = float(best["dist"])
    return dict(min_dist=md, worst={k: v for k, v in best.items() if k != "dist"} | dict(dist=md), by_segment={int(k): v for k, v in sorted(by_seg.items())},
                n_poses=len(poses), n_pairs=int(n_pairs),
                n_unverified_pairs=len(unverified), unverified_pairs=sorted([gname(a), gname(b)] for a, b in unverified), clearance_min=float(clearance_min), cutoff_m=float(dmax), ok=bool(md >= clearance_min), lever_m=float(lever_m), joint_levers={sd: v.tolist() for sd, v in jlev.items()}, pairs=pair_lists,
                tag="MODEL kinematic sweep; convex-hull GJK distance (robots/nero_arm/clearance._dist) on collision geoms; no path-tracking margin")
