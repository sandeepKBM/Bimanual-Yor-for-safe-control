"""planners/pick_grasp.py -- one-arm pick (and two-arm squeeze) planner for NERO arms + the NYU gripper.  SIMULATION ONLY, no stepping, no hardware.

    plan_pick(model, data, target, arms=("left", "right"), cfg=PickCfg()) -> GraspPlan | PickRefusal

`model, data` = a MuJoCo scene snapshot that holds the NERO robot (joints {left|right}_arm_joint1..7) and the obstacles; `data` is only read (the clearance
backend copies it).  The base does not move during a pick: the arm base poses are read from the snapshot.  `target` = the estimated object as a box in the WORLD
frame.  The object may also be a body / geom of the model (give `target.name`) or a free body inside the target box; those geoms are replaced by the analytic box
(a perception estimate, not the model's own geometry, is what the plan is checked against).

Pipeline
  1. payload gate (per-arm limit = datasheet payload, config.MANUAL, minus the gripper subtree mass; two arms split the hi mass by cfg.payload_split; a one-arm-fit object too
     heavy for one arm tries the squeeze before PAYLOAD);
  2. candidates (pure numpy, `generate_single` / `generate_squeeze`): top-down (approach -z) closing across the narrower horizontal extent with yaw offsets about the
     vertical, and side grasps on the four vertical faces (approach horizontal) closing across the horizontal tangent or across the height.  The TCP depth s along the
     approach axis is the largest that keeps (a) the OPEN jaw gap at the object's near face >= width + 2 grasp clearance (gripper.jaw_gap_m, MODEL) and (b) the palm
     front cfg.palm_standoff_m off the near face.  No depth leaves a pad overlap >= cfg.pad_overlap_min_m -> NO_GRASP_FIT for one arm;
  3. per candidate and arm, every analytic SRS IK solution (srs_ik.enumerate_solutions over the arm angle psi, 8 branches, both jaw-symmetric forms, the TCP moved so the object
     is centred between the actual pads) inside the joint limits with margin >= cfg.joint_margin_min_rad, best margin first (at most cfg.ik_keep tried);
  4. a solution passes when the grasp pose (jaws vs the target: signed distance >= 0), the pre-grasp pose, the jaw closing (first-contact angle, sound sweep of the jaw hulls
     against everything but the object), the lift pose (jaws closed on the object) and the approach / lift legs have min signed distance >= clearance.CLEARANCE_MIN to every other
     geom, same-arm link pairs included (backends/pick_clearance.py).  A leg is sampled in joint space and certified between samples: a segment passes when
     min(slack at its ends) - D/2 >= 0, D = PickClearance.motion_bound (MODEL), else it is bisected up to cfg.leg_refine_max and refused;
  5. wide objects (no single-arm fit): two side grasps on opposite vertical faces, one arm each, jaws closed, finger tips one clearance short of the faces (squeeze), both arms
     checked jointly.
Best plan = largest certified min clearance, then largest min joint-limit margin, then the generation order (deterministic).
Open items (not fixed here): no leg from the arm's current pose to the pre-grasp; during the lift the box follows the TCP translation only (its rotation, 0.5 deg measured,
is ignored); cylinder hulls are inscribed (a cylinder's hull is inside the cylinder by up to 0.86 % of its radius).

Not reused: planners/approach.py (its input is the closed-chain tab-weld problem `inp`; there is no one-arm object to plan against).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from world_model.v2.backends.pick_clearance import CLEARANCE_MIN, PEN_TOL_M, PickClearance, jaw_gap_closed, jaw_gap_open
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import nyu_gripper as NG
from world_model.v2.robots.nero_arm.srs_ik import IKSolution, SRSArm, enumerate_solutions, solve_pose

EZ = np.array([0.0, 0.0, 1.0])
TOUCH_TOL_M = 1e-4       # numerical: the first-contact search of the jaw closing stops when the jaws are this close to the object (convergence tolerance, not a clearance)


@dataclass(frozen=True)
class PickTarget:
    """estimated object, WORLD frame."""
    center: tuple            # (x, y, z) m, box centre
    half_extents: tuple      # (hx, hy, hz) m
    yaw: float               # rad about world z
    mass_kg: tuple           # (lo, hi)
    name: str = ""


@dataclass(frozen=True)
class PickCfg:
    """every tunable of the pick planner."""
    clearance_min_m: float = CLEARANCE_MIN          # ASSUMED robots/nero_arm/clearance.py CLEARANCE_MIN (5 mm, the pan pre-grasp threshold)
    grasp_clearance_m: float = NG.GRASP_CLEARANCE_M  # ASSUMED (USER 11-03 example, nyu_gripper.py): clearance per side between a pad and the object at the TCP
    payload_kg: float = C.MANUAL["payload_kg"]      # MEASURED datasheet (NERO_USER_MANUAL sec. 2.1, 3 kg per arm, "controlled test environment"); the datasheet does not say whether the rating excludes the tool
    payload_split: float = 0.5                      # USER 2026-12-09 ("approved for all of those"): a two-arm squeeze shares the hi mass equally (the split of a squeezed object is statically indeterminate)
    standoff_m: float = 0.10                        # USER 2026-12-09 ("approved for all of those"): pre-grasp distance back along the approach axis (finger tips reach +0.053 m past the TCP, nyu_gripper)
    lift_m: float = 0.10                            # USER 2026-12-09 ("approved for all of those"): straight-up lift after the grasp
    leg_step_rad: float = 0.05                      # USER 2026-12-09 ("approved for all of those"): max joint change between two clearance samples of a joint-space leg (infinity norm): the INITIAL step, refined where the sound test needs it (leg_refine_max)
    psi_step_deg: float = 5.0                       # USER 2026-12-09 ("approved for all of those"): arm-angle grid of the IK enumeration (srs_ik default is 2 deg; 5 deg is the search-time trade-off)
    joint_margin_min_rad: float = 0.05              # USER 2026-12-09 ("approved for all of those"): a solution must stay this far (about 3 deg) inside every joint limit at the pre-grasp, grasp and lift poses
    ik_keep: int = 6                                # USER 2026-12-09 ("approved for all of those"): per candidate and arm, the full check (pre-grasp, lift, legs) runs on the first this many IK solutions (best joint margin first) whose grasp pose clears (search budget)
    ik_keep_pair: int = 4                           # USER 2026-12-09 ("approved for all of those"): squeeze: solutions kept per arm after its own grasp-pose check; all pairs of those are checked jointly
    yaw_offsets_deg: tuple = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0)   # USER 2026-12-09 ("approved for all of those"): top-grasp yaw steps of the closing axis about the vertical, from the narrower box axis
    allow_top: bool = True                          # USER 2026-12-09 ("approved for all of those"): approach directions: straight down ...
    allow_side: bool = True                         # USER 2026-12-09 ("approved for all of those"): ... and horizontal onto the four vertical faces (no tilted approaches)
    side_closing: tuple = ("tangent", "vertical")   # ASSUMED: side-grasp jaw closing axis: horizontal across the face, or vertical across the height
    pad_overlap_min_m: float = 0.02                 # USER 2026-12-09 ("approved for all of those"): least length of object between the pads along the approach axis (fingertip pinch)
    palm_standoff_m: float = 0.010                  # USER 2026-12-09 ("approved for all of those"): palm front kept this far off the near face of the object at the grasp
    finger_transit_min_m: float = 0.0               # ASSUMED: SIGNED jaw-vs-object distance required on the approach leg and at the pre-close grasp pose (0 = no penetration; touching is allowed:
                                                    #   the squeeze ends with the tips on the faces)
    support_tol_m: float = 0.005                    # USER 2026-12-09 ("approved for all of those"): a static geom within this of the target box at the start is the object's support (exempt while the object is lifted off it; = clearance_min_m)
    target_match_tol_m: float = 0.01                # USER 2026-12-09 ("approved for all of those"): a free geom wholly inside the target box inflated by this is the target and is replaced by the analytic box
    dmax_m: float = 0.10                            # MODEL: clearance distances are capped here (clearance._DMAX)
    refusal_replays: int = 64                       # USER 2026-12-09 ("approved for all of those"): a COLLISION refusal recomputes the exact penetration depth of the first penetrating failure of up to this many (candidate, arm) pairs (reporting budget, ~40 ms each)
    subtract_tool_mass: bool = True                 # MODEL (conservative): the per-arm payload limit is payload_kg minus the mass of the gripper subtree (MJCF body_subtreemass of gripper_base, 0.45 kg); the datasheet does not say the rating excludes the tool
    leg_refine_max: int = 8                         # ASSUMED (search budget, not a safety bound): bisections of a leg step (leg_step_rad / 2^8) tried where the sound clearance test fails; a leg still failing is refused (COLLISION)
    squeeze: bool = True                            # ASSUMED: try the two-arm squeeze when no single-arm candidate fits the jaws


@dataclass
class GraspPlan:
    arms: tuple              # ("left",) | ("right",) | ("left","right") for a two-arm squeeze
    grasp: dict              # approach "top"|"side", yaw_rad, jaw_width_m, per-arm ee target poses (4x4 lists)
    q: dict                  # per arm: {"pregrasp": [7], "grasp": [7], "lift": [7]} joint vectors
    legs: list               # ordered joint-space legs [(name, arm, [[7] waypoints...]), ...]: approach, close, lift
    clearance_min_m: float
    clearance_pair: tuple
    joint_margin_min_rad: float
    n_candidates: int
    n_ik: int


@dataclass
class PickRefusal:
    code: str                # "UNREACHABLE" | "COLLISION" | "NO_GRASP_FIT" | "PAYLOAD"
    why: str                 # one line with the binding number
    evidence: dict


# ====================================================================== hand geometry (numbers in)
@dataclass(frozen=True)
class HandGeom:
    """NYU gripper along its approach axis, relative to the TCP (ee_grasp site), jaws open."""
    tip_rel: float           # fingertip beyond the TCP [m]
    palm_front_rel: float    # front of the palm relative to the TCP [m] (negative: behind the TCP)
    gap0: float              # open pad-to-pad gap at the TCP [m]
    slope: float             # d gap / d (distance along the approach axis) [m/m] (the jaws open as a V)
    gap_closed: float        # closed pad-to-pad gap at the TCP [m]
    tip_rel_closed: float | None = None   # fingertip beyond the TCP with the jaws closed [m] (the tips swing out as the jaws close); None = same as tip_rel


def hand_geom(palm_front_rel, tip_rel=None, tip_rel_closed=None):
    """HandGeom from robots/nero_arm (MODEL: gripper.jaw_gap_m, nyu_gripper.JAW_TIP_Z_OPEN_M / EE_GRASP_Z); palm_front_rel is measured from the compiled collision hulls
    (PickClearance.hand_extents); tip_rel defaults to the jaw-mesh tip (MEASURED nyu_gripper.JAW_TIP_Z_OPEN_M)."""
    tip = float(NG.JAW_TIP_Z_OPEN_M - NG.EE_GRASP_Z) if tip_rel is None else float(tip_rel)
    z0 = NG.EE_GRASP_Z
    g0 = jaw_gap_open(z0)
    slope = (jaw_gap_open(z0 + 0.01) - jaw_gap_open(z0 - 0.01)) / 0.02
    return HandGeom(tip, float(palm_front_rel), float(g0), float(slope), float(jaw_gap_closed(z0)), None if tip_rel_closed is None else float(tip_rel_closed))


def max_pinch_width(hand: HandGeom, cfg: PickCfg) -> float:
    """widest object one jaw pair takes: the near face as far out as cfg.pad_overlap_min_m of pad still overlaps it (MODEL, from the open V gap)."""
    return float(hand.gap0 + hand.slope * (hand.tip_rel - cfg.pad_overlap_min_m) - 2.0 * cfg.grasp_clearance_m)


def depth_for_width(w, extent, hand: HandGeom, cfg: PickCfg):
    """TCP depth s [m] into the object past its near face (negative = TCP stands outside the near face) for a closing width w and object extent along the approach axis,
    or None when the jaws cannot take it.  s = min(gap limit, palm limit); needs pad overlap >= cfg.pad_overlap_min_m."""
    need = w + 2.0 * cfg.grasp_clearance_m
    s_gap = -(need - hand.gap0) / hand.slope             # the open gap equals `need` at the face position rel = -s
    s_palm = -hand.palm_front_rel - cfg.palm_standoff_m
    s = min(s_gap, s_palm)
    if min(extent, hand.tip_rel + s) < cfg.pad_overlap_min_m:
        return None
    return float(s)


# ====================================================================== candidates (pure numpy)
@dataclass
class Candidate:
    cid: int
    kind: str                # "top" | "side" | "squeeze"
    label: str
    poses: dict              # arm -> (a, c, p): approach axis (tool z), closing axis (tool y), TCP position; key "any" = every arm
    width: float             # object width across the closing axis (single); squeeze: span between the two faces
    depth: float             # TCP depth s (single) / TCP offset outside the face (squeeze, negative)
    yaw_rad: float
    extra: dict = field(default_factory=dict)


def _axes(target):
    c, s = math.cos(target.yaw), math.sin(target.yaw)
    return np.array([c, s, 0.0]), np.array([-s, c, 0.0])


def _rotz(v, t):
    c, s = math.cos(t), math.sin(t)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def tool_rotation(a, c):
    """world rotation of the ee_grasp frame: z = approach a, y = jaw closing axis c, x = y cross z."""
    a, c = np.asarray(a, float), np.asarray(c, float)
    return np.column_stack([np.cross(c, a), c, a])


def _width(target, c):
    ex, ey = _axes(target)
    h = target.half_extents
    return float(2.0 * (h[0] * abs(c @ ex) + h[1] * abs(c @ ey) + h[2] * abs(c @ EZ)))


def generate_single(target: PickTarget, hand: HandGeom, cfg: PickCfg):
    """-> (candidates, stats).  stats = dict(n_generated, n_nofit, max_width_m, widths_nofit)."""
    ctr = np.asarray(target.center, float)
    hx, hy, hz = target.half_extents
    ex, ey = _axes(target)
    out, nofit, widths = [], 0, []
    gen = 0

    def add(kind, label, a, c, face_pt, n_out, extent, yaw):
        nonlocal gen, nofit
        gen += 1
        w = _width(target, c)
        s = depth_for_width(w, extent, hand, cfg)
        if s is None:
            nofit += 1
            widths.append(round(w, 4))
            return
        p = face_pt + np.asarray(a, float) * s                               # the near face point moved INTO the object by s along the approach axis
        out.append(Candidate(len(out), kind, label, {"any": (np.asarray(a, float), np.asarray(c, float), p)}, w, s, yaw))
    if cfg.allow_top:
        narrow = ex if hx <= hy else ey
        for dy in cfg.yaw_offsets_deg:
            c = _rotz(narrow, math.radians(dy))
            add("top", f"top yaw{dy:+.0f}", -EZ, c, ctr + EZ * hz, EZ, 2 * hz, math.atan2(c[1], c[0]))
    if cfg.allow_side:
        for nm, n_out, hf, ht in (("+x", ex, hx, hy), ("-x", -ex, hx, hy), ("+y", ey, hy, hx), ("-y", -ey, hy, hx)):
            a = -n_out
            tang = np.cross(EZ, a)
            for cl in cfg.side_closing:
                c = tang if cl == "tangent" else EZ
                add("side", f"side {nm} {cl}", a, c, ctr + n_out * hf, n_out, 2 * hf, math.atan2(a[1], a[0]))
    return out, dict(n_generated=gen, n_nofit=nofit, max_width_m=max_pinch_width(hand, cfg), widths_nofit=sorted(set(widths)))


def generate_squeeze(target: PickTarget, hand: HandGeom, cfg: PickCfg, arms=("left", "right")):
    """two side grasps on opposite vertical faces, one arm each, jaws closed, finger tips cfg.grasp_clearance_m short of each face (TCP stands the CLOSED-jaw tip length
    hand.tip_rel_closed + grasp_clearance outside the face; the tips swing out 12 mm as the jaws close; a joint-space approach cannot end exactly ON the face without the tip
    corner entering it just before, so the pinch starts one clearance away).  Both arm assignments."""
    if len(arms) != 2:
        return []
    tip = (hand.tip_rel if hand.tip_rel_closed is None else hand.tip_rel_closed) + cfg.grasp_clearance_m
    ctr = np.asarray(target.center, float)
    ex, ey = _axes(target)
    out = []
    for nm, e, h in (("x", ex, target.half_extents[0]), ("y", ey, target.half_extents[1])):
        for first in (+1, -1):                                            # arms[0] on the face +first*e, arms[1] on the opposite face
            poses = {}
            for arm, sg in zip(arms, (first, -first)):
                n_out = sg * e
                a = -n_out
                c = np.cross(EZ, a)
                poses[arm] = (a, c, ctr + n_out * (h + tip))
            out.append(Candidate(len(out), "squeeze", f"squeeze {nm} {arms[0]}{'+' if first > 0 else '-'}", poses, 2 * h, -tip,
                                 math.atan2(e[1], e[0])))
    return out


# ====================================================================== evaluation
class _Ctx:
    def __init__(self, m, data, target, arms, cfg):
        self.m, self.cfg, self.target, self.arms = m, cfg, target, tuple(arms)
        self.box = (tuple(target.center), tuple(target.half_extents), float(target.yaw))
        self.pc = PickClearance(m, data, arms, target.name, self.box, cfg.target_match_tol_m, cfg.dmax_m, cfg.support_tol_m)
        self.srs = {}
        for s in arms:
            a = SRSArm(m, s)
            a.refresh_base(self.pc.d, sync_fk=True)   # base pose AND base / lift joints of the snapshot (the IK frame and the FK residual frame agree)
            self.srs[s] = a
        self.th_closed = float(NG.THETA_MAX_RAD)
        pf = [self.pc.hand_extents(s) for s in arms]
        pcl = [self.pc.hand_extents(s, self.th_closed) for s in arms]
        self.hand = hand_geom(min(p[0] for p in pf), min(p[1] for p in pf), max(p[1] for p in pcl))
        self.jaw_y = {s: self.pc.jaw_center_y(s) for s in arms}            # MODEL: lateral offset of the pad mid-plane from the TCP, along the closing axis (compiled hulls)
        self.rjaw = self.pc.finger_sweep_radius()                          # MODEL: exact bound on a fingertip's motion per radian of jaw rotation
        gb = [int(m.body(f"{s}_arm_gripper_base").id) for s in arms]
        self.tool_kg = float(max(m.body_subtreemass[b] for b in gb))       # MODEL: gripper subtree mass from the MJCF
        self.payload_limit_kg = float(cfg.payload_kg - (self.tool_kg if cfg.subtract_tool_mass else 0.0))
        self.cmin = float(cfg.clearance_min_m)
        self.cur_key, self.replays, self.grasp_ok, self.fail_pairs = None, {}, False, {}
        self.stats = dict(n_ik=0, n_eval=0, n_fail_prelift=0, n_fail_clear=0, stage_fail={}, best_fail=(-np.inf, None, "", None), min_excess=np.inf, min_reach_gap=np.inf)

    def note_fail(self, v, pair, stage, replay):
        """keep the least-bad failed check; `replay` = a zero-argument function returning the exact (penetration depth, pair) of that check (the search runs with depth=False)."""
        self.stats["stage_fail"][stage] = self.stats["stage_fail"].get(stage, 0) + 1
        if pair:
            k = f"{pair[0]}|{pair[1]}"
            self.fail_pairs[k] = self.fail_pairs.get(k, 0) + 1
        if v <= 1e-9:                                   # penetrating (depth not computed): keep the first one per (candidate, arm) for the refusal's exact depths
            if self.cur_key not in self.replays and len(self.replays) < self.cfg.refusal_replays:
                self.replays[self.cur_key] = (stage, replay)
            return
        if v > self.stats["best_fail"][0]:
            self.stats["best_fail"] = (float(v), pair, stage, replay)

    def replay_measure(self, qs, th, **kw):
        """replay closure: the exact signed distance of pc.measure(qs, **kw) with the jaws at angle th."""
        def f():
            self.pc.set_jaw(th)
            return self.pc.measure(qs, depth=True, **kw)
        return f

    def replay_jaw(self, qs, th):
        def f():
            self.pc.set_jaw(th)
            return float(self.pc.finger_target_min(qs, depth=True)), ("jaw", "target")
        return f


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _flip(R, flipped):
    return R @ np.diag([-1.0, -1.0, 1.0]) if flipped else R


def _tcp_for(ctx, cand, s, flipped):
    """(R, p) of the TCP site for arm s: R = the tool rotation (jaw-flipped or not), p = the candidate's TCP moved so the OBJECT is centred between the actual jaw pads.
    The pad mid-plane sits jaw_y[s] off the site along the site's y axis (MODEL, compiled hulls), so the site goes to p - jaw_y * y.  Squeeze: tips on the faces, no centring."""
    a_, c_, p_ = cand.poses.get(s) or cand.poses["any"]
    R = _flip(tool_rotation(a_, c_), flipped)
    if cand.kind == "squeeze":
        return R, np.asarray(p_, float)
    return R, np.asarray(p_, float) - ctx.jaw_y[s] * R[:, 1]


def _reach_gap(arm: SRSArm, T):
    """wrist-centre distance beyond the arm's reach [m] (positive = out of reach; MODEL |W - S| vs |u0| + |w0| and ||u0| - |w0||)."""
    R, p = arm._to_base(T)
    W = p - (R @ arm.R_M.T) @ (arm.p_M - arm.W0)
    d = float(np.linalg.norm(W - arm.S))
    l1, l2 = float(np.linalg.norm(arm.u0)), float(np.linalg.norm(arm.w0))
    return max(d - (l1 + l2), abs(l1 - l2) - d)


def _grasp_solutions(ctx, arm, cand):
    """in-limit IK solutions of the candidate's grasp pose (both jaw-symmetric forms, each with its own centred TCP) with margin >= cfg, best margin first (stable order)."""
    cfg, a = ctx.cfg, ctx.srs[arm]
    cands, gap = [], np.inf
    for flipped in (False, True):
        R, p = _tcp_for(ctx, cand, arm, flipped)
        T = _T(R, p)
        gap = min(gap, _reach_gap(a, T))
        cands += [(dataclasses.replace(sol, flipped=flipped), ex) for sol, ex in enumerate_solutions(a, T, psi_step_deg=cfg.psi_step_deg, jaw_symmetric=False)]
    if not cands:
        ctx.stats["min_reach_gap"] = min(ctx.stats["min_reach_gap"], gap)
        return []
    ok = [s for s, ex in cands if ex == 0.0 and s.margin >= cfg.joint_margin_min_rad]
    ctx.stats["min_excess"] = min(ctx.stats["min_excess"], min(ex if ex > 0 else max(cfg.joint_margin_min_rad - s.margin, 0.0) for s, ex in cands))
    ctx.stats["min_reach_gap"] = min(ctx.stats["min_reach_gap"], max(gap, 0.0))
    ok.sort(key=lambda s: -round(s.margin, 9))
    return ok


def _leg(q0, q1, step):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / step)))
    return [q0 + (q1 - q0) * i / n for i in range(n + 1)]


def _nearby(ctx, arm, R_eff, p, seed):
    """in-limit IK of the pose (R_eff, p) closest to `seed` with margin >= cfg, or None."""
    sol = solve_pose(ctx.srs[arm], _T(R_eff, p), seed=seed, psi_step_deg=ctx.cfg.psi_step_deg)
    if isinstance(sol, IKSolution) and sol.margin >= ctx.cfg.joint_margin_min_rad:
        return sol
    return None


def _sound_sweep(us, ev, bound, refine_max):
    """clearance of a one-parameter path u -> configuration, SOUND under the model of PickClearance.motion_bound / finger_sweep_radius.
    ev(u) -> dict(env=signed slack of the environment rows (clearance - CLEARANCE_MIN), jaw=signed slack of the jaw-vs-object row, v=clearance [m], fv=jaw-object distance [m], pair).
    bound(a, b) -> D, an upper bound on how far ANY checked hull point (relative motion of two moving bodies: both added) moves between u=a and u=b along the path.
    A segment [a, b] is certified when min(slack_a, slack_b) - D/2 >= 0: every u in it is within half the segment of an endpoint, so within D/2 of that endpoint's hulls,
    and a hull distance changes by at most the motion.  A failing segment is bisected (its midpoint evaluated) up to refine_max times; still failing = refused.
    -> (ok, info).  ok: info = dict(us = every evaluated u (sorted), cert = lower bound of the clearance over the whole path, vmin = least sampled clearance, pair = its pair).
    not ok: info = dict(v, pair, stage_note, replay_u = the u of the failing sample or None)."""
    pts = {}

    def get(u):
        if u not in pts:
            pts[u] = ev(u)
        return pts[u]

    def sample_bad(u):
        e = get(u)
        if e["env"] < 0.0:
            return dict(v=e["v"], pair=e["pair"], note="sample", u=u)
        if e["jaw"] < 0.0:
            return dict(v=e["fv"], pair=("jaw", "target"), note="sample (jaw)", u=u)
        return None
    for u in us:
        b = sample_bad(u)
        if b:
            return False, b
    cert = np.inf
    todo = [(us[i], us[i + 1], 0) for i in range(len(us) - 1)][::-1]
    while todo:
        a, b, dep = todo.pop()
        ea, eb = pts[a], pts[b]
        d2 = 0.5 * float(bound(a, b))
        s_env = min(ea["env"], eb["env"]) - d2
        s_jaw = min(ea["jaw"], eb["jaw"]) - d2
        if s_env >= 0.0 and s_jaw >= 0.0:
            cert = min(cert, min(ea["v"], eb["v"]) - d2)
            continue
        if dep >= refine_max:
            e_ = ea if ea["env"] <= eb["env"] else eb
            if s_env < 0.0:
                return False, dict(v=min(ea["v"], eb["v"]) - d2, pair=e_["pair"], note=f"bound at the refinement limit ({refine_max} bisections)", u=None)
            return False, dict(v=min(ea["fv"], eb["fv"]) - d2, pair=("jaw", "target"), note=f"bound at the refinement limit ({refine_max} bisections)", u=None)
        mid = 0.5 * (a + b)
        bad = sample_bad(mid)
        if bad:
            return False, bad
        todo.append((mid, b, dep + 1))
        todo.append((a, mid, dep + 1))
    sv = min(pts.values(), key=lambda e: e["v"])
    return True, dict(us=sorted(pts), cert=float(cert), vmin=float(sv["v"]), pair=sv["pair"])


def _closing(ctx, qg, s):
    """close the jaws of arm s at its grasp pose qg[s]: the angle of FIRST CONTACT with the object (conservative advancement: a jaw rotation by dth moves a hull point <= rjaw x dth, so
    stepping d / rjaw never reaches the object), then the sound sweep of the jaw hulls from open to that angle against everything else (table, support, arm, other arm).
    -> (ok, dict).  ok: th (contact angle), cert (clearance lower bound over the sweep).  not ok: v, pair, replay, note."""
    pc, cmin = ctx.pc, ctx.cmin
    th_max, r = ctx.th_closed, ctx.rjaw

    def fd(th):
        pc.set_jaw(th)
        return pc.finger_target_min(qg, depth=False)
    th, d = 0.0, fd(0.0)
    for _ in range(400):
        if d <= TOUCH_TOL_M:
            break
        th += d / r
        if th >= th_max:
            return False, dict(v=0.0, pair=("jaw", "target"), note="the jaws close fully without touching the object", replay=ctx.replay_jaw(qg, th_max))
        d = fd(th)
    else:
        return False, dict(v=0.0, pair=("jaw", "target"), note="first contact not found", replay=ctx.replay_jaw(qg, th))

    def ev(u):
        pc.set_jaw(u)
        v, pair = pc.measure(qg, target="none", fingers_only=True, depth=False)
        return dict(env=v - cmin, jaw=np.inf, v=v, fv=np.inf, pair=pair)
    ok, info = _sound_sweep([th * i / 4 for i in range(5)], ev, lambda a, b: r * abs(b - a), ctx.cfg.leg_refine_max)
    if not ok:
        u = info.get("u")
        info["replay"] = ctx.replay_measure(qg, th if u is None else u, target="none", fingers_only=True)
        info["note"] = "jaw closing " + info["note"]
        return False, info
    return True, dict(th=float(th), cert=info["cert"], pair=info["pair"], vmin=info["vmin"])


def _verify(ctx, cand, sols):
    """sols = {arm: IKSolution of the grasp pose}.  Full check of one (single or joint) solution set -> dict | None (stats updated).  Stage order: grasp pose (clearance and jaws
    vs the object), pre-grasp pose, jaw closing (single-arm grasps), lift pose, approach leg, lift leg.  Jaws: open on the approach, closed on the object from the closing on
    (squeeze: closed throughout)."""
    cfg, pc, cmin = ctx.cfg, ctx.pc, ctx.cmin
    squeeze = cand.kind == "squeeze"
    th0 = ctx.th_closed if squeeze else 0.0
    ftmin = cfg.finger_transit_min_m

    def M(qs, th, **kw):
        pc.set_jaw(th)
        v_, pair_ = pc.measure(qs, depth=False, **kw)
        return v_, pair_, ctx.replay_measure(qs, th, **kw)
    ctx.stats["n_eval"] += 1
    arms = tuple(sols)
    best_v, best_pair = cfg.dmax_m, None
    poses, R_eff, qg = {}, {}, {}
    for s, sol in sols.items():
        a_, c_, _ = cand.poses.get(s) or cand.poses["any"]
        R_eff[s], p_ = _tcp_for(ctx, cand, s, sol.flipped)
        poses[s] = (a_, c_, p_)
        qg[s] = sol.q
    # --- grasp pose
    ctx.grasp_ok = False
    v, pair, rp = M(qg, th0, target="no_fingers", target_vs_static=True)
    if v < cmin:
        ctx.stats["n_fail_clear"] += 1
        ctx.note_fail(v, pair, "grasp", rp)
        return None
    pc.set_jaw(th0)
    side_fv = pc.finger_target_min(qg, per_finger=True, depth=True)             # signed: negative = a jaw inside the object
    if min(side_fv.values()) < ftmin - PEN_TOL_M:
        ctx.stats["n_fail_clear"] += 1
        ctx.note_fail(min(side_fv.values()), ("jaw", "target"), "grasp (jaw)", ctx.replay_jaw(qg, th0))
        return None
    ctx.grasp_ok = True
    best_v, best_pair = v, pair
    # --- pre-grasp and lift poses (closest IK to the grasp solution)
    qp, ql, solp, soll = {}, {}, {}, {}
    for s in arms:
        a_, c_, p_ = poses[s]
        sp = _nearby(ctx, s, R_eff[s], p_ - a_ * cfg.standoff_m, qg[s])
        sl = None if sp is None else _nearby(ctx, s, R_eff[s], p_ + EZ * cfg.lift_m, qg[s])
        if sp is None or sl is None:
            st_ = "pregrasp IK" if sp is None else "lift IK"
            ctx.stats["n_fail_prelift"] += 1
            ctx.stats["stage_fail"][st_] = ctx.stats["stage_fail"].get(st_, 0) + 1
            return None
        qp[s], ql[s], solp[s], soll[s] = sp.q, sl.q, sp, sl
    v, pair, rp = M(qp, th0, target="all")
    if v < cmin:
        ctx.stats["n_fail_clear"] += 1
        ctx.note_fail(v, pair, "pregrasp", rp)
        return None
    if v < best_v:
        best_v, best_pair = v, pair
    # --- jaw closing (the squeeze is closed already)
    th_c, close_cert = th0, None
    if not squeeze:
        ok, ci = _closing(ctx, qg, arms[0])
        if not ok:
            ctx.stats["n_fail_clear"] += 1
            ctx.note_fail(ci["v"], ci["pair"], ci["note"], ci["replay"])
            return None
        th_c, close_cert = ci["th"], ci["cert"]
        if ci["cert"] < best_v:
            best_v, best_pair = ci["cert"], ci["pair"]
    p_g = {s: pc.tcp(qg, s) for s in arms}
    # lift pose: the object (target box) moves with the TCP of the first arm; the hand holds it (jaws at the closing angle)
    ref = arms[0]
    v, pair, rp = M(ql, th_c, target="no_fingers", target_shift=pc.tcp(ql, ref) - p_g[ref], target_vs_static=True)
    if v < cmin:
        ctx.stats["n_fail_clear"] += 1
        ctx.note_fail(v, pair, "lift", rp)
        return None
    if v < best_v:
        best_v, best_pair = v, pair
    # --- legs: lock-step joint-space segments (same fractions for both arms), refined where the sound test needs it
    def qs_at(qa, qb, tau):
        return {s: qa[s] + (qb[s] - qa[s]) * tau for s in arms}

    def tau0(qa, qb):
        n = max(len(_leg(qa[s], qb[s], cfg.leg_step_rad)) for s in arms) - 1
        return [i / n for i in range(n + 1)]

    def ev_ap(tau):
        qs = qs_at(qp, qg, tau)
        pc.set_jaw(th0)
        v_, pair_ = pc.measure(qs, target="no_fingers", depth=False)
        fv = float(pc.finger_target_min(qs, depth=True))
        return dict(env=v_ - cmin, jaw=fv - ftmin, v=v_, fv=fv, pair=pair_)
    ok, info = _sound_sweep(tau0(qp, qg), ev_ap, lambda a, b: pc.motion_bound(qs_at(qp, qg, a), qs_at(qp, qg, b)), cfg.leg_refine_max)
    if not ok:
        ctx.stats["n_fail_clear"] += 1
        u = info["u"]
        qs = qs_at(qp, qg, 1.0 if u is None else u)
        rpl = ctx.replay_jaw(qs, th0) if info["pair"] == ("jaw", "target") else ctx.replay_measure(qs, th0, target="no_fingers")
        ctx.note_fail(info["v"], info["pair"], "approach leg" + ("" if info["note"] == "sample" else f" ({info['note']})"), rpl)
        return None
    ap_us = info["us"]
    if info["cert"] < best_v:
        best_v, best_pair = info["cert"], info["pair"]

    def ev_li(tau):
        qs = qs_at(qg, ql, tau)
        pc.set_jaw(th_c)
        v_, pair_ = pc.measure(qs, target="no_fingers", target_shift=pc.tcp(qs, ref) - p_g[ref], target_vs_static=True, depth=False)
        return dict(env=v_ - cmin, jaw=np.inf, v=v_, fv=np.inf, pair=pair_)
    ok, info = _sound_sweep(tau0(qg, ql), ev_li, lambda a, b: pc.motion_bound(qs_at(qg, ql, a), qs_at(qg, ql, b), tcp_arm=ref), cfg.leg_refine_max)
    if not ok:
        ctx.stats["n_fail_clear"] += 1
        u = info["u"]
        qs = qs_at(qg, ql, 1.0 if u is None else u)
        ctx.note_fail(info["v"], info["pair"], "lift leg" + ("" if info["note"] == "sample" else f" ({info['note']})"),
                      ctx.replay_measure(qs, th_c, target="no_fingers", target_shift=pc.tcp(qs, ref) - p_g[ref], target_vs_static=True))
        return None
    li_us = info["us"]
    if info["cert"] < best_v:
        best_v, best_pair = info["cert"], info["pair"]
    ap = {s: [qs_at(qp, qg, u)[s] for u in ap_us] for s in arms}
    li = {s: [qs_at(qg, ql, u)[s] for u in li_us] for s in arms}
    margin = min(min(sols[s].margin, solp[s].margin, soll[s].margin) for s in arms)
    return dict(clear=float(best_v), pair=best_pair, margin=float(margin), qp=qp, qg=qg, ql=ql, ap=ap, li=li, R=R_eff, poses=poses, th_close=float(th_c),
                side_clear={k: float(x) for k, x in side_fv.items()}, close_cert=close_cert)


def _single_eval(ctx, cand, arm):
    """every in-limit solution is tried best margin first; the grasp-pose clearance (one cheap measure) screens all of them, the full check (pre-grasp, closing, lift, legs) runs on
    the first cfg.ik_keep that pass the screen."""
    sols = _grasp_solutions(ctx, arm, cand)
    ctx.stats["n_ik"] += len(sols)
    full = 0
    ctx.cur_key = (cand.cid, arm)
    for sol in sols:
        r = _verify(ctx, cand, {arm: sol})
        if r is not None:
            return r
        if ctx.grasp_ok:
            full += 1
            if full >= ctx.cfg.ik_keep:
                break
    return None


def _squeeze_eval(ctx, cand):
    arms = ctx.arms
    keep = {}
    ctx.cur_key = (cand.cid, "squeeze")
    ctx.pc.set_jaw(ctx.th_closed)
    for s in arms:
        sols = _grasp_solutions(ctx, s, cand)
        ctx.stats["n_ik"] += len(sols)
        k = []
        for sol in sols:                                  # own-arm grasp-pose screen (the other arm at its snapshot pose), best joint margin first
            ctx.pc.set_jaw(ctx.th_closed)
            v, pair = ctx.pc.measure({s: sol.q}, target="no_fingers", target_vs_static=True, depth=False)
            fv = ctx.pc.finger_target_min({s: sol.q}, depth=True, side=s)
            if v >= ctx.cmin and fv >= ctx.cfg.finger_transit_min_m - PEN_TOL_M:
                k.append(sol)
                if len(k) >= ctx.cfg.ik_keep_pair:
                    break
            else:
                ctx.stats["n_fail_clear"] += 1
                if v < ctx.cmin:
                    ctx.note_fail(v, pair, "grasp", ctx.replay_measure({s: sol.q}, ctx.th_closed, target="no_fingers", target_vs_static=True))
                else:
                    ctx.note_fail(fv, ("jaw", "target"), "grasp (jaw)", ctx.replay_jaw({s: sol.q}, ctx.th_closed))
        keep[s] = k                                       # all pairs of these are checked jointly
    if not all(keep.values()):
        return None
    best = None
    for s0 in keep[arms[0]]:
        for s1 in keep[arms[1]]:
            r = _verify(ctx, cand, {arms[0]: s0, arms[1]: s1})
            if r is not None and (best is None or (r["clear"], r["margin"]) > (best["clear"], best["margin"])):
                best = r
    return best


# ====================================================================== plan_pick
def _refusal_from_stats(ctx, code_hint, n_gen, nofit_info, squeeze_info=None):
    st = ctx.stats
    cmin = ctx.cmin
    ev = dict(n_generated=n_gen, n_ik=st["n_ik"], n_evaluated=st["n_eval"], n_fail_prelift_ik=st["n_fail_prelift"], n_fail_clearance=st["n_fail_clear"],
              clearance_min_required_m=cmin, fail_by_stage=dict(st["stage_fail"]), **nofit_info)
    if squeeze_info:
        ev["squeeze"] = squeeze_info
    if st["n_ik"] == 0:
        gap, exc = st["min_reach_gap"], st["min_excess"]
        ev.update(best_reach_gap_m=None if not np.isfinite(gap) else float(gap), best_joint_excess_rad=None if not np.isfinite(exc) else float(exc))
        if np.isfinite(gap) and gap > 0:
            return PickRefusal("UNREACHABLE", f"no IK for any of {n_gen} candidate poses; best IK residual {gap:.3f} m (wrist centre beyond the arm's reach)", ev)
        return PickRefusal("UNREACHABLE", f"no in-limit IK for any of {n_gen} candidate poses; best joint-limit shortfall {exc:.3f} rad (margin {ctx.cfg.joint_margin_min_rad:.2f} rad)", ev)
    if st["n_fail_clear"] == 0:
        return PickRefusal("UNREACHABLE", f"{st['n_ik']} grasp IK solutions, none has an in-limit pre-grasp / lift pose ({dict(st['stage_fail'])}; margin {ctx.cfg.joint_margin_min_rad:.2f} rad)", ev)
    v, pair, stage, rp = st["best_fail"]
    if v <= 1e-9:                                                               # only penetrating failures: exact depths of the recorded ones, the least-bad is reported
        v, pair, stage = -np.inf, None, ""
        for stage_i, replay in ctx.replays.values():
            v_i, pair_i = replay()
            if v_i > v:
                v, pair, stage = float(v_i), pair_i, stage_i
    top = sorted(ctx.fail_pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ev.update(best_attempt_clearance_m=float(v), best_attempt_pair=pair, best_attempt_stage=stage, fail_pairs=dict(top))
    return PickRefusal("COLLISION", f"clearance {v * 1e3:.1f} mm < {cmin * 1e3:.0f} mm: {pair[0]}|{pair[1]} ({stage}); {st['n_ik']} IK solutions, {st['n_eval']} solutions checked; most frequent blocker {top[0][0]} x{top[0][1]}", ev)


SQUEEZE_TODO = "TODO: no friction / squeeze-force check exists; the squeeze payload is 2 x the per-arm limit with no friction number (hardware squeeze force is unknown)"


def _build_plan(ctx, cand, r, arms, n_cand):
    cfg = ctx.cfg
    h = ctx.hand
    legs = []
    for s in arms:
        legs.append(("approach", s, [list(map(float, q)) for q in r["ap"][s]]))
    for s in arms:
        legs.append(("close", s, [list(map(float, r["qg"][s]))]))
    for s in arms:
        legs.append(("lift", s, [list(map(float, q)) for q in r["li"][s]]))
    ee, pre, lift = {}, {}, {}
    for s in arms:
        a_, c_, p_ = r["poses"][s]
        ee[s] = _T(r["R"][s], p_).tolist()
        pre[s] = _T(r["R"][s], p_ - a_ * cfg.standoff_m).tolist()
        lift[s] = _T(r["R"][s], p_ + EZ * cfg.lift_m).tolist()
    top = cand.kind == "top"
    hi = float(ctx.target.mass_kg[1])
    grasp = dict(approach="top" if top else "side", kind=cand.kind, label=cand.label, yaw_rad=float(cand.yaw_rad), jaw_width_m=float(cand.width if cand.kind != "squeeze" else h.gap_closed),
                 tcp_depth_m=float(cand.depth), standoff_m=cfg.standoff_m, lift_m=cfg.lift_m, ee_pose=ee, ee_pregrasp=pre, ee_lift=lift,
                 closing_axis={s: [float(x) for x in r["poses"][s][1]] for s in arms}, approach_axis={s: [float(x) for x in r["poses"][s][0]] for s in arms},
                 payload_hi_kg={s: hi * (cfg.payload_split if len(arms) == 2 else 1.0) for s in arms}, payload_limit_kg=ctx.payload_limit_kg,
                 squeeze=cand.kind == "squeeze", leg_step_rad=cfg.leg_step_rad, jaw_close_theta_rad=r["th_close"],
                 jaw_side_clearance_m=r["side_clear"], jaw_centre_offset_m={s: ctx.jaw_y[s] for s in arms},
                 hand=dict(tip_rel_m=h.tip_rel, tip_rel_closed_m=h.tip_rel_closed, palm_front_rel_m=h.palm_front_rel, gap_open_tcp_m=h.gap0, gap_slope=h.slope))
    if cand.kind == "squeeze":
        grasp["squeeze_todo"] = SQUEEZE_TODO
    return GraspPlan(arms=tuple(arms), grasp=grasp, q={s: dict(pregrasp=[float(x) for x in r["qp"][s]], grasp=[float(x) for x in r["qg"][s]], lift=[float(x) for x in r["ql"][s]]) for s in arms},
                     legs=legs, clearance_min_m=float(r["clear"]), clearance_pair=tuple(r["pair"]) if r["pair"] else (), joint_margin_min_rad=float(r["margin"]),
                     n_candidates=n_cand, n_ik=int(ctx.stats["n_ik"]))


def plan_pick(model, data, target: PickTarget, arms=("left", "right"), cfg: PickCfg = PickCfg()):
    arms = tuple(a for a in ("left", "right") if a in tuple(arms))
    if not arms:
        raise ValueError("arms: expected a subset of ('left', 'right')")
    hi = float(target.mass_kg[1])
    ctx = _Ctx(model, data, target, arms, cfg)
    # ---- payload gate: one arm carries all of hi; the squeeze shares it (2 x the per-arm limit with the default split)
    lim = ctx.payload_limit_kg
    single_ok = hi <= lim
    squeeze_ok = len(arms) == 2 and cfg.squeeze and hi * cfg.payload_split <= lim
    pay_ev = dict(mass_hi_kg=hi, payload_kg=cfg.payload_kg, tool_mass_kg=ctx.tool_kg, per_arm_limit_kg=lim, payload_split=cfg.payload_split, arms=arms, squeeze_todo=SQUEEZE_TODO)
    lim_txt = f"{lim:.2f} kg (payload {cfg.payload_kg:.2f} kg - tool {ctx.tool_kg:.2f} kg)" if cfg.subtract_tool_mass else f"{lim:.2f} kg"
    cands, gstats = generate_single(target, ctx.hand, cfg)
    n_gen = gstats["n_generated"]
    nofit = dict(n_nofit=gstats["n_nofit"], max_pinch_width_m=gstats["max_width_m"], widths_nofit_m=gstats["widths_nofit"])
    if cands and not single_ok and not squeeze_ok:
        return PickRefusal("PAYLOAD", f"mass hi {hi:.2f} kg > per-arm limit {lim_txt} (one-arm grasp)"
                           + (f"; two-arm squeeze: {hi * cfg.payload_split:.2f} kg per arm (split {cfg.payload_split:.2f}) > limit as well" if len(arms) == 2 and cfg.squeeze else "; no two-arm squeeze available"),
                           dict(n_candidates=len(cands), **pay_ev))
    results = []
    n_eval_cands = 0
    if single_ok:
        for cand in cands:
            for arm in arms:
                n_eval_cands += 1
                r = _single_eval(ctx, cand, arm)
                if r is not None:
                    results.append((cand, r, (arm,)))
    if results:
        # deterministic: largest min clearance, then largest min joint margin, then generation order (candidate id, arm order)
        order = sorted(range(len(results)), key=lambda i: (-results[i][1]["clear"], -results[i][1]["margin"], results[i][0].cid, arms.index(results[i][2][0])))
        cand, r, ar = results[order[0]]
        return _build_plan(ctx, cand, r, ar, n_eval_cands)
    if cands and single_ok:                                                    # single-arm candidates fit the jaws but none passed
        return _refusal_from_stats(ctx, None, n_gen, nofit)
    # ---- no single-arm grasp: nothing fits one jaw pair (NO_GRASP_FIT) or the object is too heavy for one arm; try the two-arm squeeze
    widths = gstats["widths_nofit"]
    if cands:
        fit_msg = f"one arm: mass hi {hi:.2f} kg > per-arm limit {lim_txt}"
    else:
        fit_msg = (f"NO_GRASP_FIT for one arm: narrowest closing width {min(widths):.3f} m > widest pinch {gstats['max_width_m']:.3f} m"
                   if widths else "NO_GRASP_FIT for one arm: no approach direction enabled")
    if len(arms) != 2 or not cfg.squeeze:
        return PickRefusal("NO_GRASP_FIT", fit_msg + "; no second arm for a squeeze", dict(n_generated=n_gen, **nofit, arms=arms))
    if not squeeze_ok:
        return PickRefusal("PAYLOAD", f"mass hi {hi:.2f} kg x split {cfg.payload_split:.2f} = {hi * cfg.payload_split:.2f} kg > per-arm limit {lim_txt} (squeeze); {fit_msg}", dict(**nofit, **pay_ev))
    sq = generate_squeeze(target, ctx.hand, cfg, arms)
    sres = []
    for cand in sq:
        r = _squeeze_eval(ctx, cand)
        if r is not None:
            sres.append((cand, r))
    if sres:
        order = sorted(range(len(sres)), key=lambda i: (-sres[i][1]["clear"], -sres[i][1]["margin"], sres[i][0].cid))
        cand, r = sres[order[0]]
        return _build_plan(ctx, cand, r, arms, len(sq))
    rf = _refusal_from_stats(ctx, None, len(sq), nofit, squeeze_info=dict(n_candidates=len(sq), one_arm=fit_msg, squeeze_todo=SQUEEZE_TODO))
    rf.why = f"{fit_msg}; squeeze: {rf.why}"
    return rf
