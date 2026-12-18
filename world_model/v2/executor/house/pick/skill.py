"""pick/skill.py -- planning (worker thread) + the non-blocking pick state machine (sim thread).  SIMULATION ONLY.

Control path (nothing new is invented): joint REFERENCES -> the UNMODIFIED FL-MPC (teleop.arm.ArmCtl.tau, 200 Hz, torque box + arm-arm / table-floor rows inside the QP).
  * TRANSIT  : straight-line joint-space slew of the reference (<= 0.5 rad/s, synchronised) from the current pose to the pre-grasp IK solution.
  * APPROACH / SQUEEZE / LIFT : grasp.hands.HandServo (Cartesian hand target -> DLS IK -> ctl.set_ref), the same path as the operator tray jog / GraspAssist.
  * FINGERS  : position target slewed at 0.04 m/s (the finger actuator keeps its 20 N forcerange; the pick rig uses the friction-rig gain kp = 2000 N/m, scene.FINGER_KP_GRASP).
The base never moves (Cmd.twist = 0 is the caller's job; PickSession.step does not touch the base / lift).

Single arm  (top-down rim pinch):  READY -> TRANSIT (via a pose above the pre-grasp) -> Cartesian servo onto the pre-grasp (pad centre >= 5 cm above the object top) -> APPROACH straight down
                               until the pad centre is ~0-1.6 cm from the object top (the palm / wrist-camera housing hit the object lower than that: measured by the planner's
                               grasp-height / hand-offset search) -> CLOSE (stall on the object) -> LIFT 10 cm -> HOLD.  The pads therefore grip the top ~1 cm of the object.
Bimanual    (paddle squeeze):  READY -> TRANSIT both hands (via poses 14 cm higher: the wrists re-orient above the object) to 10 cm outside the two opposite faces (approach along the
                               hand-to-hand axis, jaws vertical, fingers closed, squeeze height >= 15 cm above the table: the camera housing hangs below the hand) -> APPROACH to the
                               planned squeeze pose (fingertips 3 cm inside the ESTIMATED faces; contact declared when a hand stalls, proprioception only) -> SQUEEZE 0.6 s ->
                               LIFT both hands by the same 10 cm (relative pose kept) -> HOLD.  The fingertip boxes (link7/8, 3.6 cm beyond the ee site) are what touches the faces.
Failures (reported, never hidden): UNREACHABLE (no IK within joint limits), COLLISION (planned path / runtime contact with furniture), NO_GRASP (fingers closed on nothing / never touched),
SLIP (grip lost during lift / hold: finger gap closes, or the two hands drift together), TIMEOUT, CANCELLED.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import mujoco

from world_model.v2.core.config import config
from world_model.v2.backends.house import arms as AR
from world_model.v2.backends.house.teleop import sim as S
from world_model.v2.backends.house.grasp.hands import HandServo
from world_model.v2.planners.house.pick import ik as IK
from world_model.v2.planners.house.pick.nero_plan import NeroWaypoints, PickCfg
from world_model.v2.backends.house.pick import props as PP
from world_model.v2.backends.pick_clearance import CLEARANCE_MIN

from world_model.v2.planners.house.pick.propose import ISO_RATIO as PR_ISO

TICK = S.TICK
SIDES = ("left", "right")
LIFT_M = 0.10
PRE_UP = 0.09                  # single: pre-grasp height above the grasp pose
PRE_OUT = 0.10                 # bimanual: pre-grasp standoff outside the faces
V_JOINT = 0.5                  # rad/s transit
V_APPROACH = 0.05              # m/s
V_LIFT = 0.05
V_CLOSE = 0.04                 # m/s per finger
FINGER_TIP = 0.1358 - 0.1       # fingertip boxes of link7/8 end 3.6 cm beyond the ee_grasp site along the approach axis (derived model: link7 origin 0.1358, box y -0.03..0)
SQUEEZE_Z_MIN = 0.15            # [m] squeeze height above the support plane (measured: the horizontal-approach hand's wrist-camera housing hangs ~14 cm below the axis and hits the table below 0.14)
SQUEEZE = 0.030                # bimanual: commanded depth beyond the contact [m]
SQUEEZE_BIAS = 0.0             # (extra, unused)
HOLD_S = 2.0
LIFT_TOL = 0.02                # [m] z tolerance of the lift goal (a loaded hand sags 1-1.5 cm: measured 0.923 vs 0.936)
CONTACT_LAG = 0.006            # guarded move: hand lags target by this much -> contact [m]
T_MAX = dict(TRANSIT=16.0, APPROACH=16.0, CLOSE=4.0, LIFT=6.0)
TRANSIT_TOL = 0.25            # [rad] joint error accepted at the end of the joint-space transit
SITE_TO_PAD = IK.SITE_TO_PAD

# ---- arms=nero (the joint-space leg follower; every value below is used ONLY when the plan is a NeroWaypoints)
V_LEG = 0.15                   # [rad/s] USER 2026-12-09 ("T3 numbers approved"): joint speed (inf-norm) along the planner's approach / lift legs; about the Piper path's 0.05 m/s Cartesian (V_APPROACH / V_LIFT) at the NERO arm length
FRAC_RATE = 0.8                # [1/s] USER 2026-12-09 ("T3 numbers approved"): opening-fraction slew of the NYU gripper = the Piper close rate 0.04 m/s over its 0.05 m finger travel (full travel 1.25 s)
# the track-card phase box (e_phase key of backends.pick_clearance.load_track_card) each skill state is judged against by the box-exit monitor
STATE_BOX = dict(TRANSIT="transit", APPROACH="approach", CLOSE="approach", SQUEEZE="approach", LIFT="lift", HOLD="lift_pose")
SETTLE_TOL = 0.02              # [rad] USER 2026-12-09 ("T3 numbers approved"): joint error of every active arm accepted as "arrived" at the end of a leg (the planner's clearance is 5 mm; 0.02 rad at the wrist is ~1 cm)
LIFT_ERR_TOL = 0.05            # [rad] USER 2026-12-09 ("T3 numbers approved"): looser end-of-lift error (a loaded arm sags)
KI_REF = 1.2                   # [1/s] USER 2026-12-09 ("T3 numbers approved"): integral gain of the reference trim (the Piper HandServo's ki): joint stiction leaves 0.03-0.06 rad of steady error at rest (measured, bottle / mug picks), which is 1.5-3 cm at the hand
KI_CLIP = 0.12                 # [rad] USER 2026-12-09 ("T3 numbers approved"): bound of the reference trim per joint
KI_SPEED = 0.05                # [rad/s] USER 2026-12-09 ("T3 numbers approved"): the trim integrates only while the active arms move slower than this
# Reference-speed scale of the nero legs (a MEASUREMENT knob, nero_track_card speed levels; 1.0 = the values above).  It scales the transit slew, the leg speed, the trim's speed gate
# and divides the TRANSIT / APPROACH / LIFT time limits, so a slower level keeps the same distance budget.
SPEED_SCALE = float(config().pick_speed_scale)
if SPEED_SCALE != 1.0:
    V_JOINT *= SPEED_SCALE
    V_LEG *= SPEED_SCALE
    KI_SPEED *= SPEED_SCALE
    T_MAX = {k: (v / SPEED_SCALE if k in ("TRANSIT", "APPROACH", "LIFT") else v) for k, v in T_MAX.items()}
# ---- arms=nero whole-body transit (HPP): base + lift + arm on one PATH CLOCK.  Control rate and action scaling are the teleop's own and unchanged: the skill writes ONE Cmd per 20 ms tick
# (Cmd.twist = body twist target [m/s, m/s, rad/s], Cmd.lift_v [m/s]; sim.tick slew-limits it with BaseSim.A_HW / LIFT_A_HW and integrates the mocap base and the lift reference; the arms
# stay the unmodified FL-MPC at 200 Hz on joint references).  The command goes through the shield like an operator's (runs/house/teleop/web/server.py, hub -> shield -> sim.tick).
V_BASE = 0.20                  # [m/s]    ASSUMED (raised to the user): path speed of the base along the HPP transit (full stick is BaseSim.V_STICK 0.9 m/s)
W_BASE = 0.15                  # [rad/s]  ASSUMED: path yaw rate of the base (full stick 1.2 rad/s)
V_LIFT_PATH = 0.05             # [m/s]    ASSUMED: path speed of the lift (LIFT_V_MAX is 0.12 m/s)
A_BASE = 0.5                   # [m/s^2]  ASSUMED: acceleration limit of the base command (the shield's cup rows alter a command that steps: its jerk row is |da| <= ShieldCfg.jerk_max dt = 0.3 m/s^2 per tick)
A_YAW = 0.3                    # [rad/s^2] ASSUMED
J_BASE = 8.0                   # [m/s^3]  ASSUMED: jerk limit of the base command (the shield's own ShieldCfg.jerk_max is 15)
J_YAW = 4.0                    # [rad/s^3] ASSUMED
A_LIFT = 0.2                   # [m/s^2]  ASSUMED: lift rate command, acceleration limit (hardware slew LIFT_A_HW 1.5)
J_LIFT = 5.0                   # [m/s^3]  ASSUMED
K_BASE = 3.0                   # [1/s]    ASSUMED: gain of the base pose error in the twist command (the feed-forward is the path velocity)
K_LIFT = 3.0                   # [1/s]    ASSUMED: gain of the lift reference error in the lift rate command
# Tracking error while the path clock advances (review 2026-12-10).  The path is validated with the planner's clearance margin (CLEARANCE_MIN, 5 mm); the following error of the base / lift / arm eats it.  Choice: PAUSE the
# clock whenever an error is margin-sized (half the margin, the other half stays for the sampling of the path), instead of inflating the clearance by the old 30 mm / 0.05 rad / 12 mm hold tolerances (an inflated
# clearance of 35 mm would make the goal and the approach infeasible next to the object).  MODEL = CLEARANCE_MIN / 2 over the lever of each quantity.
_ERR_BUDGET_M = 0.5 * CLEARANCE_MIN
CROSS_HOLD_M = 0.015                                # [m]   ASSUMED (raised to the user): CROSS-TRACK error (distance of the measured whole-body state from the planned PATH, each component in metres at its lever: base xy 1, yaw 0.586 (farthest
                                                   #       chassis corner), lift 1, arm joint 1.23 (sampled reach)) above which the clock waits.  The margin-sized value (CLEARANCE_MIN / 2 = 2.5 mm) STALLS: clock 0.4 of 7.6 s in 25 s; 8 mm -> 530 hold ticks and
                                                   #       the cross-track still reached 21 mm; 15 mm -> 30 hold ticks, max 28 mm (h5 bottle, n = 1 each).  Unpaused max 29 mm / arm lag 0.084 rad.  So the planned 5 mm clearance is NOT kept at execution: sampled
                                                   #       guarantee for the PLANNED path only; pausing cannot enforce it (open: arm cross-track needs a controller change or a larger planned margin).
WB_HOLD_POS_M = 0.03                               # [m]      ASSUMED (unchanged, 12-09): ALONG-path lag of the base behind its time reference above which the clock waits
WB_HOLD_YAW_RAD = 0.05                             # [rad]    ASSUMED (unchanged)
WB_HOLD_LIFT_M = 0.012                             # [m]      ASSUMED (unchanged)
WB_HOLD_ARM_RAD = 0.15                             # [rad]    ASSUMED: ALONG-path lag of the arm behind its time reference (measured max 0.084 rad, h5 bottle) above which the clock waits
ARM_FF = True                                      # USER 2026-12-10 ("Fix the lag"): feed the planned arm path AHEAD of the clock (positions and velocities over the MPC horizon) to the arm controller instead of a constant reference.  Control rate,
                                                   # horizon, weights, constraints and action scaling are NOT changed; set False for the old behaviour.
CART_WINDOW_S = 2.0                                # [s]  window of the planned path (in clock time) searched for the nearest point in the Cartesian deviation (ASSUMED numerical choice)
CART_WINDOW_LEG = 1.5                              # [segments] the same for the approach / lift legs
X_LEVER = np.array([1.0, 1.0, 0.586, 1.0] + [1.23] * 7)    # metres per unit: base x, y, yaw | lift | arm joints
CROSS_WINDOW = 80                                  # path segments around the clock searched for the nearest point of the path
WB_END_POS_M = 0.01            # [m]      ASSUMED: base position error accepted as "arrived" at the end of the whole-body transit
WB_END_YAW_RAD = 0.02          # [rad]    ASSUMED
WB_END_LIFT_M = 0.008          # [m]      ASSUMED
WB_END_SPEED = 0.02            # [m/s]    ASSUMED: base speed accepted as "stopped"
SHIELD_STOP_NORM = 0.05        # ASSUMED: the shield altered the skill's command (||(u_safe - u_cmd) / V_STICK||) by more than this for SHIELD_STOP_TICKS consecutive ticks = a shield stop
SHIELD_STOP_TICKS = 5          # ASSUMED (0.1 s)
SHIELD_LIFT_STOP_MS = 0.02     # ASSUMED: lift rate change by the shield that counts as an intervention [m/s]
# Jaw-gap thresholds of the NYU gripper (pad-to-pad gap at the TCP = gripper.jaw_gap_m of the jaw hinge angle).  Chosen between the two measured distributions, at the midpoint of
# (max settled gap closed on nothing, min settled gap on the mug), rounded to the mm:
#   settled gap closed on nothing  n = 10: p50 22.913 mm, max 22.913 mm  (the closed stop; the spread is 1e-6 m)
#   settled gap on the mug         n = 10: p50 51.9 mm, min 47.7 mm, max 56.7 mm (diameters 50..60 mm, evenly spaced)
#   gap 2 s after the mug was dropped in the HOLD  n = 10: 22.913 mm (it crosses 35 mm 0.04-0.08 s after the drop)
# Sim only: the skill reads the true hinge angles (no encoder noise), the jaws are rigid.  An object narrower than ~35 mm at the TCP cannot be told from an empty close.
NERO_NO_GRASP_GAP_M = 0.035   # MEASURED /common/users/ss5772/bimanual_data/results/nero_gap_card_2026-12-09/CARD.json (n = 10 + 10, runs/house/pick/nero_gap_card.py)
NERO_SLIP_GAP_M = 0.035       # MEASURED same card (n = 10 holds, n = 10 drops)


def _R_cols(x, y, z):
    return np.stack([x, y, z], 1)


@dataclass
class Waypoints:
    mode: str
    arms: tuple                         # ("left",) | ("right",) | ("left","right")
    q_via: dict = field(default_factory=dict)       # optional high via-pose before the pre-grasp (arm -> q): the hand arrives from above
    q_pre: dict = field(default_factory=dict)       # arm -> q (6)
    q_grasp: dict = field(default_factory=dict)
    q_lift: dict = field(default_factory=dict)
    goal_pre: dict = field(default_factory=dict)    # arm -> (hand origin p, R) of the pre-grasp pose (HandServo converges here before the approach)
    goal_grasp: dict = field(default_factory=dict)  # arm -> (hand origin p, R) in the robot frame (HandServo convention)
    goal_lift: dict = field(default_factory=dict)
    app_dir: dict = field(default_factory=dict)     # arm -> approach axis (3,)
    width: float = 0.0
    ik: dict = field(default_factory=dict)
    note: str = ""


def _arm_geom_mask(sim):
    """geoms of the yor_root subtree (the robot itself; the tray / cup are NOT part of it).  Mocked sims without a MuJoCo model get an all-False mask."""
    try:
        m = sim.m
        root = m.body("yor_root").id
        anc = np.zeros(m.nbody, bool)
        for b in range(m.nbody):
            x = b
            while x > 0:
                if x == root:
                    anc[b] = True
                    break
                x = int(m.body_parentid[x])
        return anc[m.geom_bodyid]
    except Exception:      # noqa: BLE001
        return np.zeros(1, bool)


def _is_nero(wp):
    return isinstance(wp, NeroWaypoints)


class PlanError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


# ====================================================================================== planning (worker thread; reads sim.m only, scratch MjData)
class Scratch:
    """collision / FK scratch on a COPY of the sim state (made on the sim thread by snapshot())."""

    def __init__(self, sim):
        self.m = sim.m
        self.d = mujoco.MjData(sim.m)
        mujoco.mj_copyData(self.d, sim.m, sim.d)
        root = sim.m.body("yor_root").id
        anc = np.zeros(sim.m.nbody, bool)
        for b in range(sim.m.nbody):
            x = b
            while x > 0:
                if x == root:
                    anc[b] = True
                    break
                x = int(sim.m.body_parentid[x])
        self.arm_geom = anc[sim.m.geom_bodyid]
        self.lq, self.rq = np.asarray(sim.ctl.lq), np.asarray(sim.ctl.rq)
        self.qL0, self.qR0 = sim.d.qpos[self.lq].copy(), sim.d.qpos[self.rq].copy()
        self.fing = {s: [int(sim.m.jnt_qposadr[sim.m.joint(n).id]) for n in AR.arm_desc().finger_joint_names(s)] for s in SIDES}     # arm description (Piper joint7 / joint8)

    fingers = PP.FINGER_OPEN                      # finger opening used by the collision checks (bimanual plans set 0: closed paddles)

    def contacts(self, qL, qR, allow_body=None, fingers=None):
        fingers = self.fingers if fingers is None else fingers
        m, d = self.m, self.d
        d.qpos[self.lq], d.qpos[self.rq] = qL, qR
        for s in SIDES:
            if AR.arm_desc().kind == "piper":
                d.qpos[self.fing[s][0]], d.qpos[self.fing[s][1]] = fingers, -fingers
            else:                                         # NERO: opening fraction (the Piper default `PP.FINGER_OPEN` = open -> the arm row's open fraction)
                AR.arm_desc().set_fingers(m, d, s, AR.arm_desc().finger_open if fingers == PP.FINGER_OPEN else fingers)
        mujoco.mj_forward(m, d)
        bad = []
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(c.geom1), int(c.geom2)
            if not (self.arm_geom[a] or self.arm_geom[b]):
                continue
            ba, bb = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
            if allow_body is not None and (m.body(ba).name == allow_body or m.body(bb).name == allow_body):
                continue
            bad.append((m.body(ba).name, m.body(bb).name, float(c.dist)))
        return bad


def path_clear(scr, qa0, qa1, side_idx, other_q, allow_body=None, step=0.04):
    """straight joint-space path of ONE arm (side_idx 0 left / 1 right) qa0->qa1 with the other arm at other_q.  -> list of colliding pairs at the first bad sample or []."""
    n = max(2, int(math.ceil(np.abs(qa1 - qa0).max() / step)) + 1)
    for t in np.linspace(0.0, 1.0, n):
        qa = qa0 + t * (qa1 - qa0)
        qL, qR = (qa, other_q) if side_idx == 0 else (other_q, qa)
        bad = scr.contacts(qL, qR, allow_body)
        if bad:
            return bad
    return []


def path_clear_both(scr, qL0, qL1, qR0, qR1, allow_body=None, step=0.04):
    n = max(2, int(math.ceil(max(np.abs(qL1 - qL0).max(), np.abs(qR1 - qR0).max()) / step)) + 1)
    for t in np.linspace(0.0, 1.0, n):
        bad = scr.contacts(qL0 + t * (qL1 - qL0), qR0 + t * (qR1 - qR0), allow_body)
        if bad:
            return bad
    return []


def _jaw_dir_top(yaw_b):
    """jaw axis (horizontal) for a top-down pinch across the object's narrow side whose direction is yaw_b."""
    return np.array([math.cos(yaw_b), math.sin(yaw_b), 0.0])


GRIP_ABOVE_TOP = (-0.010, -0.005, 0.0, 0.005, 0.010, 0.016)   # [m] pad-centre heights relative to the object top tried at the grasp (lowest = most pad overlap first): the wrist-camera housing / palm hit the object when the hand is too low
GRASP_OFFSETS = (0.0, -0.012, 0.012, -0.024, 0.024)     # [m] hand shift along the gripper x axis (perpendicular to the jaws): the wrist-camera housing (left/right_arm_iphone_body capsule,
                                                         # r 2 cm, 5 cm beside the fingers) otherwise touches objects wider than ~4 cm in a top-down pinch


def plan_single(scr, obj, arm_order, ik_n_random=16):
    """obj: dict(centroid, extent (a,b,h), yaw, top_z, base_z).  -> Waypoints.  Raises PlanError(UNREACHABLE | COLLISION).  Arms are tried in `arm_order`, and for each arm the
    hand offsets GRASP_OFFSETS until a pose with a collision-free transit / descent exists."""
    a, b, h = obj["extent"]
    c = np.asarray(obj["centroid"], float)
    zg0 = obj["top_z"]
    # jaws across the narrow side: its direction is yaw + 90 deg (yaw = direction of the long axis); an isotropic footprint (round / square) uses the robot y axis (the reachable one)
    yaw_b = (obj.get("yaw", 0.0) + math.pi / 2) if a >= PR_ISO * b else math.pi / 2
    jaw = _jaw_dir_top(yaw_b)
    app = np.array([0.0, 0.0, -1.0])
    xg = np.cross(jaw, app)                                    # gripper x axis (y x z)
    errs = []
    for arm in arm_order:
        si = SIDES.index(arm)
        q_now = (scr.qL0, scr.qR0)[si]
        q_oth = (scr.qR0, scr.qL0)[si]
        for (dx, dzt) in [(dx, dzt) for dzt in GRIP_ABOVE_TOP for dx in GRASP_OFFSETS]:
            zg = max(zg0 + dzt, obj["base_z"] + 0.02)
            zp = max(zg + PRE_UP, obj["top_z"] + 0.05)                  # pad centre height at the pre-grasp: the pads must clear the object's top
            site = lambda z, dx=dx: np.array([c[0], c[1], 0.0]) + dx * xg + np.array([0.0, 0.0, z - SITE_TO_PAD])
            q_g, ig = IK.solve(site(zg), app, jaw, arm, seeds_q=[q_now], n_random=ik_n_random)
            if q_g is None:
                if dx == 0.0 and dzt == GRIP_ABOVE_TOP[0]:
                    errs.append(f"{arm}: grasp pose unreachable (IK residual pos {ig['pos_err']*1000:.0f} mm)")
                if ig["pos_err"] > 0.03:
                    break                                          # clearly out of reach: do not burn IK time on the other offsets
                continue
            bad = scr.contacts(*((q_g, q_oth) if si == 0 else (q_oth, q_g)))
            if bad:
                if dx == GRASP_OFFSETS[-1] and dzt == GRIP_ABOVE_TOP[-1]:
                    errs.append(f"{arm}: grasp pose collides {bad[0][0]}<->{bad[0][1]} (tried hand offsets {GRASP_OFFSETS}, heights {GRIP_ABOVE_TOP})")
                continue
            q_p, ip = IK.solve(site(zp), app, jaw, arm, seeds_q=[q_g, q_now], n_random=8)
            q_l, il = IK.solve(site(zg + LIFT_M), app, jaw, arm, seeds_q=[q_g, q_p], n_random=8)
            if q_p is None or q_l is None:
                errs.append(f"{arm}: pre-grasp / lift pose unreachable (offset {dx*1000:.0f} mm)")
                continue
            # transit: READY -> (via pose above the pre-grasp) -> pre-grasp; falls back to the direct joint-space path when no via pose is reachable
            q_v, bad = None, []
            for dz in (0.10, 0.06, 0.03):
                qv, iv = IK.solve(site(zp + dz), app, jaw, arm, seeds_q=[q_p, q_now], n_random=8)
                if qv is None:
                    continue
                bad = path_clear(scr, q_now, qv, si, q_oth) or path_clear(scr, qv, q_p, si, q_oth)
                if not bad:
                    q_v = qv
                    break
            if q_v is None:
                bad = path_clear(scr, q_now, q_p, si, q_oth)
                if bad:
                    errs.append(f"{arm}: transit path collides {bad[0][0]}<->{bad[0][1]}")
                    continue
            bad = path_clear(scr, q_p, q_g, si, q_oth)
            if bad:
                errs.append(f"{arm}: descent collides {bad[0][0]}<->{bad[0][1]} (offset {dx*1000:.0f} mm)")
                continue
            w = Waypoints("single", (arm,), note=" | ".join(errs))
            if q_v is not None:
                w.q_via[arm] = q_v
            w.q_pre[arm], w.q_grasp[arm], w.q_lift[arm] = q_p, q_g, q_l
            for nm, q in (("pre", q_p), ("grasp", q_g), ("lift", q_l)):
                p_site, R = IK.fk(arm, q)
                {"pre": w.goal_pre, "grasp": w.goal_grasp, "lift": w.goal_lift}[nm][arm] = (p_site - 0.1 * R[:, 2], R)
            w.app_dir[arm] = app
            w.width = b
            w.ik = dict(grasp=ig, pre=ip, lift=il, hand_offset_mm=round(dx * 1000, 1), pad_above_top_mm=round(dzt * 1000, 1))
            return w
    code = "COLLISION" if any("collides" in e for e in errs) else "UNREACHABLE"
    raise PlanError(code, "; ".join(errs))


def plan_bimanual(scr, obj, axis_yaw, ik_n_random=16):
    scr.fingers = 0.0
    a, b, h = obj["extent"]
    c = np.asarray(obj["centroid"], float)
    u = np.array([math.cos(axis_yaw), math.sin(axis_yaw), 0.0])
    if u[1] < 0:
        u = -u                                          # left hand on the +y side
    # width along u: whichever of (a, b) matches the axis; the plan carries it
    width = float(obj.get("width_axis", a))
    zc = obj["base_z"] + min(max(0.5 * h, SQUEEZE_Z_MIN), h - 0.03)       # the horizontal-approach hand's lowest point (camera housing) must clear the table
    w = Waypoints("bimanual", SIDES)
    w.width = width
    face = {"left": c + u * (width / 2), "right": c - u * (width / 2)}
    app = {"left": -u, "right": u}                      # each hand points at the object
    jaw = np.array([0.0, 0.0, 1.0])
    res = {}
    for arm in SIDES:
        si = SIDES.index(arm)
        q_now = (scr.qL0, scr.qR0)[si]
        f = face[arm].copy(); f[2] = zc
        out = -app[arm]                                  # direction away from the object
        q_pre, ip = IK.solve(f + out * (PRE_OUT + FINGER_TIP), app[arm], jaw, arm, seeds_q=[q_now], n_random=ik_n_random)
        if q_pre is None:
            raise PlanError("UNREACHABLE", f"{arm}: pre-squeeze pose unreachable (pos residual {ip['pos_err']*1000:.0f} mm)")
        q_g, ig = IK.solve(f + out * (FINGER_TIP - SQUEEZE), app[arm], jaw, arm, seeds_q=[q_pre], n_random=4)
        q_l, il = IK.solve(f + out * (FINGER_TIP - SQUEEZE) + np.array([0, 0, LIFT_M]), app[arm], jaw, arm, seeds_q=[q_g], n_random=4)
        if q_g is None or q_l is None:
            raise PlanError("UNREACHABLE", f"{arm}: squeeze / lift pose unreachable")
        q_t, it = IK.solve(f + out * (0.03 + FINGER_TIP), app[arm], jaw, arm, seeds_q=[q_pre], n_random=4)       # 3 cm outside the face: last contact-free pose
        if q_t is None:
            raise PlanError("UNREACHABLE", f"{arm}: touch-standoff pose unreachable")
        res[arm] = (q_pre, q_g, q_l, ip, ig, il, q_t)
    qpL, qpR = res["left"][0], res["right"][0]
    # transit: READY -> via (the pre-squeeze poses raised by dz: the wrists re-orient above the object) -> pre-squeeze; direct path when no via is collision-free
    via, bad = None, []
    for dz in (0.14, 0.10, 0.18, 0.06):
        vq = {}
        for arm in SIDES:
            f = face[arm].copy(); f[2] = zc
            vq[arm], _ = IK.solve(f - app[arm] * (PRE_OUT + FINGER_TIP) + np.array([0, 0, dz]), app[arm], jaw, arm, seeds_q=[res[arm][0], (scr.qL0, scr.qR0)[SIDES.index(arm)]], n_random=8)
        if vq["left"] is None or vq["right"] is None:
            continue
        bad = path_clear_both(scr, scr.qL0, vq["left"], scr.qR0, vq["right"]) or path_clear_both(scr, vq["left"], qpL, vq["right"], qpR)
        if not bad:
            via = vq
            break
    if via is None:
        bad = path_clear_both(scr, scr.qL0, qpL, scr.qR0, qpR)
        if bad:
            raise PlanError("COLLISION", f"transit path collides {bad[0][0]}<->{bad[0][1]}")
    else:
        w.q_via.update(via)
    bad = path_clear_both(scr, qpL, res["left"][6], qpR, res["right"][6], step=0.02)
    if bad:
        raise PlanError("COLLISION", f"approach collides {bad[0][0]}<->{bad[0][1]} ({bad[0][2]*1000:.0f} mm)")
    for arm in SIDES:
        q_pre, q_g, q_l, ip, ig, il, _qt = res[arm]
        w.q_pre[arm], w.q_grasp[arm], w.q_lift[arm] = q_pre, q_g, q_l
        for nm, q in (("pre", q_pre), ("grasp", q_g), ("lift", q_l)):
            p_site, R = IK.fk(arm, q)
            {"pre": w.goal_pre, "grasp": w.goal_grasp, "lift": w.goal_lift}[nm][arm] = (p_site - 0.1 * R[:, 2], R)
        w.app_dir[arm] = app[arm]
        w.ik[arm] = dict(pre=ip, grasp=ig, lift=il)
    return w


def check_reach(scr, obj, plan_mode, arm=None, axis_yaw=0.0):
    """cheap reachability probe for the veto: IK of the grasp pose only (no path / collision)."""
    a, b, h = obj["extent"]
    c = np.asarray(obj["centroid"], float)
    if plan_mode == "single":
        zg = obj["top_z"] - 0.005
        yaw_b = (obj.get("yaw", 0.0) + math.pi / 2) if a >= PR_ISO * b else math.pi / 2
        q, i = IK.solve(np.array([c[0], c[1], zg - SITE_TO_PAD]), np.array([0, 0, -1.0]), _jaw_dir_top(yaw_b), arm,
                        seeds_q=[(scr.qL0, scr.qR0)[SIDES.index(arm)]], n_random=6)
        return q is not None
    return None


# ====================================================================================== the state machine (sim thread, 50 Hz, never blocks)
class PickSkill:
    """one pick.  step(sim) once per teleop tick BEFORE sim.tick(); sets joint references (ctl.set_ref) and finger targets (d.ctrl).  Pure bookkeeping otherwise: O(1) per tick."""

    def __init__(self, sim, wp: Waypoints, target_body=None, squeeze=SQUEEZE, log=None):
        self.sim, self.wp, self.target_body = sim, wp, target_body
        self.squeeze = squeeze
        self.log = log or (lambda *a: None)
        self.arms = wp.arms
        self.ai = {s: SIDES.index(s) for s in self.arms}
        of = sim.of
        self.qref = {"left": of.qL.copy(), "right": of.qR.copy()}
        self.nero = _is_nero(wp)
        self.hs = None if self.nero else HandServo(sim)             # nero: joint-space legs of the planner (no Cartesian servo)
        self.arm_geom = _arm_geom_mask(sim)
        if self.hs is not None:
            self.hs.ki = 0.0 if wp.mode == "bimanual" else self.hs.ki
        self.state = "TRANSIT"
        self._via_done = False
        self._hist = {}
        self._settle = 0
        self._stage = "pre"
        self._stage_t = sim.t
        self.t0 = sim.t
        self.t_state = sim.t
        self.fail = None            # (code, message)
        self.fq = {s: self._open_amt() for s in SIDES}       # finger position target per side: Piper = slide magnitude [m], nero = opening fraction (arm row `finger_open`)
        self._leg = None
        self._trim = {s: np.zeros(AR.arm_desc("nero").nv) for s in SIDES} if self.nero else None      # nero: integral reference trim (see KI_REF)
        self.close_target = 0.0 if wp.mode == "single" else 0.0
        self.contact_goal = {}
        self.timeline = [("TRANSIT", sim.t)]
        self.gap_hist = []
        self.gap_closed = None
        self.hold_t0 = None
        self.max_sep0 = None
        self.cancelled = False
        self.lift_goal_set = False
        self.furniture_contacts = 0
        self.min_gap = None
        self.sep0 = None
        self.info = {}
        self.motion = dict(twist=np.zeros(3), lift_v=0.0)     # the base / lift command this skill wants for the NEXT tick (the caller passes it through the shield into sim.tick)
        self._wbs = None
        self._shield_n = 0
        self.shield_interventions = 0
        self.wb_base0 = None
        self.wb_track_max = dict(pos_m=0.0, yaw_rad=0.0, lift_m=0.0, arm_rad=0.0, cross_m=0.0)
        self.wb_hold_ticks = 0
        self.cart_max = dict(transit=0.0, approach=0.0, lift=0.0)                   # MEASURED Cartesian deviation of robot hull points from the planned path, max per phase (executor/house/pick/cart_dev.py)
        self._cd = None
        self.record_track = False                                                    # the card harness sets it: per-tick tracking rows in self.track_series
        self.track_series = []

    # ---------------------------------------------------------------- helpers
    def _enter(self, st):
        self.log(f"[pick] {self.state} -> {st} (t={self.sim.t - self.t0:.2f}s)")
        self.state = st
        self.t_state = self.sim.t
        self.timeline.append((st, self.sim.t))

    def _fail(self, code, msg):
        """record the failure (first one wins).  After the arm left READY (APPROACH / SQUEEZE / CLOSE / LIFT / HOLD) the skill first recovers like a cancel (RELEASE -> RETREAT to READY_Q,
        `recovering` is True) and only then ends in FAILED, so a retry plans its transit from READY instead of from the failed grasp pose.  Other failures (TRANSIT) end in FAILED at once."""
        if self.fail is None:
            self.fail = (code, msg)
        self.log(f"[pick] FAILED {code}: {msg}")
        if self.state in ("APPROACH", "SQUEEZE", "CLOSE", "LIFT", "HOLD"):
            self._enter("RELEASE")
        elif self.state not in ("RELEASE", "RETREAT"):
            self._enter("FAILED")

    @property
    def recovering(self):
        """True while a failed pick opens the fingers and retreats to READY_Q (state RELEASE / RETREAT with the failure code already set)."""
        return self.fail is not None and self.state in ("RELEASE", "RETREAT")

    def _fingers(self):
        d, m = self.sim.d, self.sim.m
        out = {}
        for s in SIDES:
            n7, n8 = AR.arm_desc().finger_joint_names(s)
            q7 = float(d.qpos[m.jnt_qposadr[m.joint(n7).id]])
            q8 = float(d.qpos[m.jnt_qposadr[m.joint(n8).id]])
            out[s] = (q7, q8)
        return out

    def _open_amt(self):
        """finger target of an OPEN gripper in the arm row's units: Piper = PP.FINGER_OPEN [m] (= row.finger_open), nero = opening fraction 1.0 (gripper.OPEN_FRAC)."""
        return AR.arm_desc("nero").finger_open if self.nero else PP.FINGER_OPEN

    def gap(self, s):
        q7, q8 = self._fingers()[s]
        if self.nero:                        # NYU gripper: the two hinge angles are equal (q7 - q8 = 0 always); the pad-to-pad gap at the TCP is a MODEL function of the angle
            from world_model.v2.robots.nero_arm import gripper as G
            return float(G.jaw_gap_m(0.5 * (q7 + q8)))
        return q7 - q8                       # inner-face separation of the pads [m]

    def _write_fingers(self):
        d, m = self.sim.d, self.sim.m
        for s in SIDES:
            AR.arm_desc().set_finger_ctrl(m, d, s, self.fq[s])             # Piper: joint7 = +fq, joint8 = -fq

    def _slew_fingers(self, target, sides=None):
        dq = (FRAC_RATE if self.nero else V_CLOSE) * TICK
        for s in (sides or self.arms):
            self.fq[s] = max(target, self.fq[s] - dq) if target < self.fq[s] else min(target, self.fq[s] + dq)

    def _slew_ref(self, goal):
        """synchronised straight-line joint slew of the reference of every active arm toward goal[arm]; -> max remaining |dq|."""
        rem = 0.0
        for s in self.arms:
            e = goal[s] - self.qref[s]
            n = float(np.abs(e).max())
            lim = V_JOINT * TICK
            self.qref[s] = goal[s].copy() if n <= lim else self.qref[s] + e * (lim / n)
            rem = max(rem, n)
        if self.nero:
            self._write_ref()
        else:
            self.sim.ctl.set_ref(self.qref["left"], self.qref["right"])
            self.sim.of.qL, self.sim.of.qR = self.qref["left"].copy(), self.qref["right"].copy()
        return rem

    def _arm_speed(self):
        d, ctl = self.sim.d, self.sim.ctl
        return max(float(np.abs(d.qvel[ctl.ld if s == "left" else ctl.rd]).max()) for s in self.arms)

    def _arm_err(self, s):
        d, ctl = self.sim.d, self.sim.ctl
        q = d.qpos[ctl.lq] if s == "left" else d.qpos[ctl.rq]
        return float(np.abs(q - self.qref[s]).max())

    def _servo_goal(self, which):
        for s in self.arms:
            p, R = (self.wp.goal_grasp if which == "grasp" else self.wp.goal_lift)[s]
            self.hs.set_goal(self.ai[s], p, R)

    def _check_runtime_contacts(self):
        """furniture contact of any arm geom (table / house; props and the stowed tray are not furniture)."""
        sim = self.sim
        d = sim.d
        n = 0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (sim.house_geom[g1] and self.arm_geom[g2]) or (sim.house_geom[g2] and self.arm_geom[g1]):
                n += 1
        self.furniture_contacts += n
        return n

    # ---------------------------------------------------------------- the tick
    def step(self, sim=None):
        sim = sim or self.sim
        st = self.state
        wp = self.wp
        self.motion = dict(twist=np.zeros(3), lift_v=0.0)
        if st in ("FAILED", "DONE_RELEASED"):
            self._write_fingers()
            return
        self._check_runtime_contacts()
        el = sim.t - self.t_state
        if self.cancelled and st not in ("RELEASE", "RETREAT"):
            self._enter("RELEASE")
            st = "RELEASE"
            el = 0.0
        if self.nero and st in ("RELEASE", "RETREAT"):
            self._monitor_box(st)
        if self.nero and st in ("TRANSIT", "APPROACH", "CLOSE", "SQUEEZE", "LIFT", "HOLD"):
            self._step_nero(st, el)
        elif st == "TRANSIT":
            self._slew_fingers(PP.FINGER_OPEN if wp.mode == "single" else 0.0)
            via = bool(wp.q_via) and not self._via_done
            rem = self._slew_ref(wp.q_via if via else wp.q_pre)
            # joint-reference slew only brings the hands NEAR the goal (the wrist joints keep ~0.1-0.15 rad of friction offset, measured); HandServo's Cartesian integral removes it in APPROACH
            settled = rem < 1e-6 and max(self._arm_err(s) for s in self.arms) < TRANSIT_TOL and self._arm_speed() < 0.03
            self._settle = self._settle + 1 if settled else 0
            if self._settle >= 8:
                self._settle = 0
                if via:
                    self._via_done = True
                else:
                    self._begin_servo()
                    self._enter("APPROACH")
            elif el > T_MAX["TRANSIT"]:
                self._fail("TIMEOUT", "transit did not converge")
        elif st == "APPROACH":
            self._slew_fingers(PP.FINGER_OPEN if wp.mode == "single" else 0.0)
            self.hs.step(TICK)
            if self._stage == "pre":                                  # Cartesian servo onto the pre-grasp pose first (removes the transit offset), then go in
                if all(self.hs.at_goal(self.ai[s], tol_p=0.004, tol_r=math.radians(3.0)) for s in self.arms) and sim.t - self._stage_t > 0.4:
                    self._stage = "down"
                    self._stage_t = sim.t
                    self._servo_goal("grasp")
            elif wp.mode == "single":
                if all(self.hs.at_goal(self.ai[s], tol_p=0.004, tol_r=math.radians(3.0)) for s in self.arms) and sim.t - self._stage_t > 0.5:
                    self._enter("CLOSE")
            else:
                self._bimanual_approach(sim.t - self._stage_t)
            if self.state == "APPROACH" and el > T_MAX["APPROACH"]:
                self._fail("NO_GRASP" if (wp.mode == "bimanual" and self._stage == "down") else "TIMEOUT", f"approach ({self._stage}) did not reach its goal / contact")
        elif st == "CLOSE":                                   # single only
            s = self.arms[0]
            self.hs.step(TICK)
            self._slew_fingers(0.0)
            g = self.gap(s)
            self.gap_hist.append(g)
            if len(self.gap_hist) > 12:
                self.gap_hist.pop(0)
            stalled = len(self.gap_hist) >= 12 and (max(self.gap_hist) - min(self.gap_hist)) < 0.0006
            # judge only the SETTLED gap: the finger joints lag their slewed targets, so when the targets reach 0 the gap still
            # reads a few mm on an empty close (pick video: 4.3 mm, 2.8 mm one tick later) and a miss would pass as a grip
            if stalled:
                if g < 0.004:
                    self._fail("NO_GRASP", f"fingers closed on nothing (gap {g*1000:.1f} mm)")
                elif g > self.wp.width + 0.015:
                    self._fail("NO_GRASP", f"jaws stalled at {g*1000:.0f} mm, object width {self.wp.width*1000:.0f} mm")
                elif el > 0.6:
                    self.info["gap_at_grip_mm"] = round(g * 1000, 1)
                    self.gap_closed = g
                    self.min_gap = g
                    self._servo_goal("lift")
                    self._enter("LIFT")
            if self.state == "CLOSE" and el > T_MAX["CLOSE"]:
                self._fail("NO_GRASP", "close timed out")
        elif st == "SQUEEZE":                                 # bimanual: let the force build for 0.6 s then lift
            self.hs.step(TICK)
            if el > 0.6:
                self._servo_goal("lift")
                self.sep0 = self._hand_sep()
                self._enter("LIFT")
        elif st == "LIFT":
            self.hs.step(TICK)
            if wp.mode == "single":
                self._slew_fingers(0.0)               # keep driving the jaws toward closed: grip force = kp * (jaw q - target) on the object
            self._slip_check()
            if self.state == "LIFT" and self._lift_done():
                self.hold_t0 = sim.t
                self._enter("HOLD")
            elif self.state == "LIFT" and el > T_MAX["LIFT"]:
                self._fail("TIMEOUT", "lift did not reach the goal")
        elif st == "HOLD":
            self.hs.step(TICK)
            if wp.mode == "single":
                self._slew_fingers(0.0)
            self._slip_check()
        elif st == "RELEASE":
            if self.hs is not None and self.hs.active:
                self.hs.step(TICK)
            self._slew_fingers(self._open_amt())
            if self.nero:
                self._decay_trim()
            if el > 1.0:
                self._enter("RETREAT")
        elif st == "RETREAT":
            if self.hs is not None:
                self.hs.active = False
            if self.nero:
                self._decay_trim()
            self._slew_fingers(self._open_amt())
            rem = self._slew_ref({s: np.asarray(PP.READY_Q[s] if AR.arm_desc().kind == "piper" else self.sim.rig.info["ready_q"][s], float) for s in self.arms})
            if rem < 1e-6 and el > 0.5:
                self._enter("FAILED" if self.fail is not None else "DONE_RELEASED")      # a recovered failure keeps its code and ends FAILED (also when a cancel came meanwhile)
        self._write_fingers()

    # ---------------------------------------------------------------- pieces
    def _begin_servo(self):
        hs = self.hs
        hs.start_from_current()
        for k in (0, 1):
            if SIDES[k] not in self.arms:
                hs.goal[k] = None
                hs.tgt[k] = None
        hs.v_max = V_APPROACH
        self._stage, self._stage_t = "pre", self.sim.t
        for s in self.arms:
            self.contact_goal[s] = None
            p, R = self.wp.goal_pre[s]
            hs.set_goal(self.ai[s], p, R)

    # ---------------------------------------------------------------- arms=nero: follow the planner's joint-space legs (FL-MPC tracks the references)
    def _leg_dev(self, L):
        """Cartesian deviation of the hull points from the leg's planned polyline (approach / lift legs: base and lift as they are, the active arm along the path), recorded per phase."""
        ph = {"APPROACH": "approach", "LIFT": "lift"}.get(self.state)
        if ph is None or len(self.arms) != 1 or not hasattr(self.sim, "ctrl_pose"):          # (a test stub without the base pose measures nothing)
            return
        if L.get("cd") is None:
            from world_model.v2.executor.house.pick import cart_dev as CD
            arm = self.arms[0]
            pts = np.asarray(L["paths"][arm], float)
            n = len(pts)
            pose = np.asarray(self.sim.ctrl_pose(), float)
            L["cd"] = CD.CartDeviation(self.sim, arm)
            L["cd"].set_reference(np.tile(pose, (n, 1)), np.full(n, self.sim.lift_actual()), pts, np.arange(n, dtype=float))
        e = L["cd"].deviation(L["u"], CART_WINDOW_LEG)
        self.cart_max[ph] = max(self.cart_max[ph], e)
        self.info["cart_dev_max_m"] = dict(self.cart_max)
        if self.record_track:
            self.track_series.append(dict(t=float(self.sim.t), cross_m=e, phase=ph))

    def _begin_leg(self, paths):
        """start a polyline per active arm; the current reference is its first point (the arm may have drifted from the planned first sample)."""
        P = {s: [self.qref[s].copy()] + [np.asarray(q, float) for q in paths[s][1:]] for s in self.arms}
        self._leg = dict(paths=P, u=0.0, n=len(next(iter(P.values()))) - 1)

    def _advance_leg(self, v):
        """advance the polyline progress by v [rad/s] (inf-norm of the current segment, all arms lock-step), write the interpolated references; -> arrived at the end?"""
        L = self._leg
        n = L["n"]
        self._leg_dev(L)
        if n > 0 and L["u"] < n:
            i = min(int(L["u"]), n - 1)
            seg = max(float(np.abs(L["paths"][s][i + 1] - L["paths"][s][i]).max()) for s in self.arms)
            L["u"] = min(float(n), L["u"] + v * TICK / max(seg, 1e-6))
        i = min(int(L["u"]), max(n - 1, 0))
        f = L["u"] - i if n > 0 else 0.0
        for s in self.arms:
            p = L["paths"][s]
            self.qref[s] = p[0].copy() if n == 0 else p[i] * (1.0 - f) + p[i + 1] * f
        self._write_ref()
        if ARM_FF and n > 0 and hasattr(self.sim.ctl, "fl"):                 # a controller without the FL-MPC (the test stubs) keeps the plain reference
            self._leg_ff(L, v)
        return L["u"] >= n

    def _leg_ff(self, L, v):
        """feed-forward along a leg: the reference over the MPC horizon = the polyline ahead, progressing at the same rate (inf-norm speed v [rad/s] of the current segment) as _advance_leg, with its velocity."""
        ctl = self.sim.ctl
        NP, DT = ctl.fl.NP, ctl.fl.DT
        n = L["n"]
        for s in self.arms:
            p = L["paths"][s]
            u, qs = L["u"], []
            for k in range(NP + 1):
                i = min(int(u), max(n - 1, 0))
                f = u - i
                qs.append(p[i] * (1.0 - f) + p[i + 1] * f if u < n else p[n].copy())
                seg = max(max(float(np.abs(L["paths"][s2][min(i + 1, n)] - L["paths"][s2][i]).max()) for s2 in self.arms), 1e-6)
                u = min(float(n), u + v * DT / seg) if u < n else float(n)
            q = np.array(qs) + self._trim[s]
            vel = np.zeros_like(q)
            vel[:-1] = (q[1:] - q[:-1]) / DT
            vel[-1] = vel[-2] if NP >= 1 else 0.0
            ctl.set_ref_traj(s, q, vel)

    def _write_ref(self):
        """nero: the controller reference = the nominal reference + the integral trim of each active arm (the nominal one is what the legs, `_arm_err` and the plan use)."""
        ref = {s: self.qref[s] + (self._trim[s] if s in self.arms else 0.0) for s in SIDES}
        self.sim.ctl.set_ref(ref["left"], ref["right"])
        self.sim.of.qL, self.sim.of.qR = self.qref["left"].copy(), self.qref["right"].copy()

    def _decay_trim(self):
        for s in SIDES:
            self._trim[s] *= 0.97                         # the trim is let go over ~1 s while the arm opens / retreats

    def _integrate_trim(self):
        """stiction trim: while the active arms are (nearly) still, integrate the joint error of the nominal reference into the commanded one."""
        if self._arm_speed() > KI_SPEED:
            return
        d, ctl = self.sim.d, self.sim.ctl
        for s in self.arms:
            q = d.qpos[ctl.lq if s == "left" else ctl.rq]
            self._trim[s] = np.clip(self._trim[s] + KI_REF * TICK * (self.qref[s] - q), -KI_CLIP, KI_CLIP)

    def _entry_gate(self, phase):
        """per-joint entry gate of the next phase (nero): {arm: (7,)} = the phase box of that arm's own track card (backends.pick_clearance.load_track_card: the e_j the planner's same-arm margin
        of that phase uses, so a leg that ends inside the gate starts the next phase inside its box); None for an arm whose card is unusable (the scalar tolerance alone then applies)."""
        from world_model.v2.backends.pick_clearance import gate_card
        g = {}
        for s in self.arms:
            card = gate_card(s)
            ep = (card.get("e_phase") or {}).get(phase) if card.get("e_j") is not None else None
            g[s] = None if ep is None else np.asarray(ep, float)
        self.info.setdefault("entry_gates", {})[phase] = {s: (None if v is None else [round(float(x), 5) for x in v]) for s, v in g.items()}
        return g

    def _monitor_box(self, st):
        """run-time box-exit monitor (nero), every tick: |q_j - qref_j| of every active arm against the phase box of its own card (STATE_BOX); an exit is recorded in info["box_exits"] per (state, arm, joint)
        with the first sim time, the largest size and the number of ticks (recording only: the skill does not stop on it).  RELEASE / RETREAT have no box (the planner's same-arm check covers the
        transit, approach and lift legs; the card has no RELEASE / RETREAT phase): their largest error is logged under info["unboxed_max_rad"]."""
        ph = STATE_BOX.get(st)
        if ph is None:
            if st in ("RELEASE", "RETREAT"):
                u = self.info.setdefault("unboxed_max_rad", {})
                for s in self.arms:
                    e = self._arm_err_vec(s)
                    u[f"{st}:{s}"] = [float(x) for x in np.maximum(u.get(f"{st}:{s}", np.zeros(7)), e)]
            return
        gate = self._gate_box(ph)
        ex = self.info.setdefault("box_exits", {})
        for s in self.arms:
            bx = gate.get(s)
            if bx is None:
                continue
            err = self._arm_err_vec(s)
            for jn in np.nonzero(err > bx)[0]:
                k = f"{st}:{s}:j{int(jn) + 1}"
                e_ = ex.setdefault(k, dict(state=st, arm=s, joint=int(jn) + 1, box_phase=ph, box_rad=float(bx[jn]), first_t=float(self.sim.t - self.t0), max_rad=0.0, n_ticks=0))
                e_["max_rad"] = max(e_["max_rad"], float(err[jn]))
                e_["n_ticks"] += 1

    def _gate_box(self, phase):
        c = self.__dict__.setdefault("_boxes", {})
        if phase not in c:
            from world_model.v2.backends.pick_clearance import gate_card
            c[phase] = {}
            for s in self.arms:
                card = gate_card(s)
                ep = (card.get("e_phase") or {}).get(phase) if card.get("e_j") is not None else None
                c[phase][s] = None if ep is None else np.asarray(ep, float)
        return c[phase]

    def _gate(self, phase):
        """the entry gate of `phase`, read once per phase and skill (BIMANUAL_PICK_ENTRY_GATES=0: the scalar tolerances only, the earlier behaviour)."""
        if not config().pick_entry_gates:
            return None
        c = self.__dict__.setdefault("_gates", {})
        if phase not in c:
            c[phase] = self._entry_gate(phase)
        return c[phase]

    def _arm_err_vec(self, s):
        d, ctl = self.sim.d, self.sim.ctl
        q = d.qpos[ctl.lq] if s == "left" else d.qpos[ctl.rq]
        return np.abs(q - self.qref[s])

    def _arrived(self, tol, n_ticks=8, gate=None):
        """every active arm within `tol` of its reference and nearly still for n_ticks consecutive ticks; with `gate` ({arm: (7,)} per-joint box of the next phase, see _entry_gate) every joint is
        also inside its own gate (the gate only tightens: |err_j| < min(tol, gate_j))."""
        if gate is None:
            ok = max(self._arm_err(s) for s in self.arms) < tol and self._arm_speed() < 0.03
        else:
            ok = all(bool(np.all(self._arm_err_vec(s) < (tol if gate.get(s) is None else np.minimum(tol, gate[s])))) for s in self.arms) and self._arm_speed() < 0.03
        self._settle = self._settle + 1 if ok else 0
        if self._settle >= n_ticks:
            self._settle = 0
            return True
        return False

    # ---------------------------------------------------------------- arms=nero: the HPP whole-body transit (path clock)
    def _begin_wb(self):
        """path = [the current base pose / lift reference / arm reference] + the planner's samples 1..n; segment durations from the speed limits; the clock starts at 0."""
        wb, sim = self.wp.wb, self.sim
        pose = np.asarray(sim.ctrl_pose(), float)
        self.wb_base0 = pose.copy()
        base = np.vstack([pose[None, :], np.asarray(wb.base, float)[1:]])
        yaw = np.unwrap(np.asarray(wb.base, float)[:, 2])
        base[:, 2] = pose[2] + (yaw - yaw[0])                                 # the planned yaw increments, from the measured yaw
        lift = np.concatenate([[float(sim.lift_actual())], np.asarray(wb.lift, float)[1:]])      # the planner's start state is the MEASURED lift (q_start), not the commanded reference: a static offset between the two (4.9 mm seen) must not be tracking error
        arm = self.arms[0]
        P = [self.qref[arm].copy()] + [np.asarray(q, float) for q in self.wp.transit[arm][1:]]
        n = len(P) - 1
        dt = np.zeros(n)
        for i in range(n):
            dt[i] = max(float(np.abs(P[i + 1] - P[i]).max()) / V_JOINT, float(np.hypot(*(base[i + 1, :2] - base[i, :2]))) / V_BASE, abs(float(base[i + 1, 2] - base[i, 2])) / W_BASE,
                        abs(float(lift[i + 1] - lift[i])) / V_LIFT_PATH, 1e-3)
        T = np.concatenate([[0.0], np.cumsum(dt)])
        self._wbs = dict(base=base, lift=lift, arm=P, T=T, dt=dt, t=0.0, n=n, t_max=2.0 * float(T[-1]) + 10.0, v=np.zeros(4), a=np.zeros(4))     # v, a: the commanded (vx, vy, wz, lift rate) and its acceleration
        self.info["wb_plan_duration_s"] = round(float(T[-1]), 2)
        from world_model.v2.executor.house.pick import cart_dev as CD
        self._cd = CD.CartDeviation(sim, arm)
        self._cd.set_reference(base, lift, np.asarray(P), T)

    def _min_h(self):
        """diagnostic (record mode, only while the arm lags): the arm-arm HOCBF row value of the controller (backends/nero adapters.PairBarriers.min_h: keypoint-sphere distance minus the radii and D_MIN; the QP holds h >= 0)."""
        if not hasattr(self, "_pb"):
            from world_model.v2.nero import adapters as NA
            self._pb = NA.PairBarriers(self.sim.m)
        return float(self._pb.min_h(self.sim.d))

    def _nearest_other(self, arm_diag=False):
        """diagnostic (record mode, only while the arm lags): the closest pair (active-arm geom, any other collidable geom of the model) -> (distance m, body, body)."""
        import mujoco as mj
        m, d = self.sim.m, self.sim.d
        arm = self.arms[0]
        if not hasattr(self, "_diag_g"):
            act = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and (arm + "_arm") in m.body(int(m.geom_bodyid[g])).name]
            oth = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and g not in act]
            self._diag_g = (act, oth)
        act, oth = self._diag_g
        best = (9.9, "", "")
        fromto = np.zeros(6)
        c = d.geom_xpos
        for g in act:
            for h in oth:
                if np.linalg.norm(c[g] - c[h]) > 0.8:
                    continue
                dist = mj.mj_geomDistance(m, d, g, h, 0.1, fromto)
                if dist < best[0]:
                    best = (round(float(dist), 4), m.body(int(m.geom_bodyid[g])).name, m.body(int(m.geom_bodyid[h])).name)
        return best

    def _arm_env_contacts(self):
        """diagnostic (record mode): contacts between a geom of the active arm and a geom that is not part of the robot: [(body, body, dist m)]."""
        m, d = self.sim.m, self.sim.d
        arm = self.arms[0]
        rob = ("left_arm", "right_arm", "yor", "Lift", "Slider")
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.body(int(m.geom_bodyid[c.geom1])).name, m.body(int(m.geom_bodyid[c.geom2])).name
            if (arm + "_arm") in b1 + " " + b2 and not (b1.startswith(rob) and b2.startswith(rob)):
                out.append((b1, b2, round(float(c.dist), 4)))
        return out[:4]

    def _write_ref_ff(self, arm, t):
        """feed-forward: the active arm's reference over the MPC horizon = the planned path at t, t + DT, ... (clamped at its end) with its finite-difference velocity (+ the integral trim)."""
        W, ctl = self._wbs, self.sim.ctl
        NP, DT = ctl.fl.NP, ctl.fl.DT
        ts = np.minimum(t + DT * np.arange(NP + 1), float(W["T"][-1]))
        q = np.array([self._wb_ref(x)[2] for x in ts]) + self._trim[arm]
        v = np.zeros_like(q)
        v[:-1] = (q[1:] - q[:-1]) / DT
        v[-1] = v[-2] if NP >= 1 else 0.0
        v[ts >= float(W["T"][-1]) - 1e-9] = 0.0
        ctl.set_ref_traj(arm, q, v)

    def _wb_ref(self, t):
        W = self._wbs
        i = int(min(np.searchsorted(W["T"], t, side="right") - 1, W["n"] - 1)) if W["n"] > 0 else 0
        i = max(i, 0)
        f = 0.0 if W["n"] == 0 else float(np.clip((t - W["T"][i]) / W["dt"][i], 0.0, 1.0))
        lerp = lambda a: a[i] * (1.0 - f) + a[i + 1] * f
        slope = lambda a: (a[i + 1] - a[i]) / W["dt"][i]
        if W["n"] == 0:
            return W["base"][0], W["lift"][0], W["arm"][0], np.zeros(3), 0.0
        return lerp(W["base"]), float(lerp(W["lift"])), lerp(np.asarray(W["arm"])), slope(W["base"]), float(slope(W["lift"]))

    def _cross_track(self):
        """distance [m, max over components at their levers] of the measured whole-body state (base x, y, yaw, lift, active arm) from the planned PATH (nearest point of the polyline in the weighted space,
        searched around the clock)."""
        W, sim = self._wbs, self.sim
        pose = np.asarray(sim.ctrl_pose(), float)
        arm = self.arms[0]
        qa = sim.d.qpos[sim.ctl.lq] if arm == "left" else sim.d.qpos[sim.ctl.rq]
        i0 = int(min(np.searchsorted(W["T"], W["t"], side="right") - 1, W["n"] - 1)) if W["n"] > 0 else 0
        lo, hi = max(0, i0 - CROSS_WINDOW), min(W["n"], i0 + CROSS_WINDOW)
        if "X" not in W:
            yaw = W["base"][:, 2]
            W["X"] = np.hstack([W["base"][:, :2], yaw[:, None], np.asarray(W["lift"], float)[:, None], np.asarray(W["arm"], float)]) * X_LEVER
        ref_yaw = W["base"][min(max(i0, 0), W["n"]), 2]
        yaw_m = ref_yaw + math.atan2(math.sin(pose[2] - ref_yaw), math.cos(pose[2] - ref_yaw))
        x = np.concatenate([[pose[0], pose[1], yaw_m, sim.lift_actual()], np.asarray(qa, float)]) * X_LEVER
        best = float("inf")
        for j in range(lo, hi):
            a_, b_ = W["X"][j], W["X"][j + 1]
            d_ = b_ - a_
            den = float(d_ @ d_)
            t = 0.0 if den < 1e-18 else min(1.0, max(0.0, float((x - a_) @ d_) / den))
            dv = np.abs(x - (a_ + t * d_))
            if float(dv.max()) < best:
                best = float(dv.max())
                self._cross_parts = dict(base_xy_m=float(np.hypot(dv[0], dv[1])), yaw_rad=float(dv[2] / X_LEVER[2]), lift_m=float(dv[3]), arm_rad=float(dv[4:].max() / X_LEVER[4]))
        return best

    def _advance_wb(self):
        """one tick of the whole-body transit: advance the path clock unless the base / lift lags its reference, write the arm reference, set self.motion (body twist + lift rate).  -> the clock reached the end."""
        W, sim = self._wbs, self.sim
        pose = np.asarray(sim.ctrl_pose(), float)
        ref_b, ref_h, _, _, _ = self._wb_ref(W["t"])
        e_xy = float(np.hypot(*(ref_b[:2] - pose[:2])))
        e_yaw = abs(math.atan2(math.sin(ref_b[2] - pose[2]), math.cos(ref_b[2] - pose[2])))
        e_h = abs(ref_h - sim.lift_actual())
        for k, v in (("pos_m", e_xy), ("yaw_rad", e_yaw), ("lift_m", e_h)):
            self.wb_track_max[k] = max(self.wb_track_max[k], v)
        e_arm = max(self._arm_err(s) for s in self.arms)
        self.wb_track_max["arm_rad"] = max(self.wb_track_max.get("arm_rad", 0.0), e_arm)
        e_cross = self._cd.deviation(W["t"], CART_WINDOW_S)                                # Cartesian, hull points, sim truth
        self.cart_max["transit"] = max(self.cart_max["transit"], e_cross)
        self.info["cart_dev_max_m"] = dict(self.cart_max)
        self.wb_track_max["cross_m"] = max(self.wb_track_max.get("cross_m", 0.0), e_cross)
        if self.record_track and "wb_ref_min_h_m" not in self.info:
            self._min_h()
            self.info["wb_ref_min_h_m"] = round(self._cd.ref_min_h(self._pb), 4)
        if self.record_track:
            self._cross_track()                                                             # the weighted per-channel components (diagnostics only)                                                        # the cross-track card harness (runs/house/pick/cross_track_card.py): one row per tick
            self.track_series.append(dict(t=float(W["t"]), along_xy_m=e_xy, along_yaw_rad=e_yaw, along_lift_m=e_h, along_arm_rad=float(e_arm), cross_m=e_cross, phase="transit", ctl_ok=bool(getattr(self.sim.ctl, "last_ok", True)), arm_contacts=self._arm_env_contacts(), min_h=(self._min_h() if e_arm > 0.05 else None), n_infeasible=int(getattr(self.sim.ctl, "n_infeasible", 0)), **self._cross_parts))
        if e_xy > WB_HOLD_POS_M or e_yaw > WB_HOLD_YAW_RAD or e_h > WB_HOLD_LIFT_M or e_arm > WB_HOLD_ARM_RAD or e_cross > CROSS_HOLD_M:
            self.wb_hold_ticks = getattr(self, "wb_hold_ticks", 0) + 1                        # the clock waits (recorded: info["wb_hold_ticks"])
            self.info["wb_hold_ticks"] = self.wb_hold_ticks
        else:
            W["t"] = min(float(W["T"][-1]), W["t"] + TICK)
        ref_b, ref_h, ref_q, v_b, v_h = self._wb_ref(W["t"])
        arm = self.arms[0]
        self.qref[arm] = np.asarray(ref_q, float)
        self._write_ref()
        if ARM_FF:
            self._write_ref_ff(arm, W["t"])
        done = W["t"] >= float(W["T"][-1])
        vw = K_BASE * (ref_b[:2] - pose[:2]) + (np.zeros(2) if done else v_b[:2])
        c, s_ = math.cos(pose[2]), math.sin(pose[2])
        ub = np.array([c * vw[0] + s_ * vw[1], -s_ * vw[0] + c * vw[1]])
        wz = K_BASE * math.atan2(math.sin(ref_b[2] - pose[2]), math.cos(ref_b[2] - pose[2])) + (0.0 if done else float(v_b[2]))
        lim = S.BS.V_STICK
        ub = np.clip(ub, -lim[:2], lim[:2])
        wz = float(np.clip(wz, -lim[2], lim[2]))
        lv = float(np.clip(K_LIFT * (ref_h - sim.lift_actual()) + (0.0 if done else v_h), -S.LIFT_V_MAX, S.LIFT_V_MAX))      # feedback on the MEASURED height (the reference sim.lift_h integrates the rate and absorbs the actuator's static offset)
        tgt = np.array([ub[0], ub[1], wz, lv])
        A = np.array([A_BASE, A_BASE, A_YAW, A_LIFT])
        J = np.array([J_BASE, J_BASE, J_YAW, J_LIFT])
        a_des = np.clip((tgt - W["v"]) / TICK, -A, A)                       # jerk- and acceleration-limited command: the shield's cup rows reject a stepped one
        a_new = np.clip(a_des, W["a"] - J * TICK, W["a"] + J * TICK)
        W["a"], W["v"] = a_new, W["v"] + a_new * TICK
        self.motion = dict(twist=W["v"][:3].copy(), lift_v=float(W["v"][3]))
        return done

    def _wb_why(self):
        """what still misses at the end of the whole-body transit (for the TIMEOUT message)."""
        W, sim = self._wbs, self.sim
        pose = np.asarray(sim.ctrl_pose(), float)
        ref_b, ref_h = W["base"][-1], W["lift"][-1]
        s0 = self.arms[0]
        ctl = sim.ctl
        qa = sim.d.qpos[ctl.lq] if s0 == "left" else sim.d.qpos[ctl.rq]
        e = np.abs(qa - self.qref[s0])
        j = int(np.argmax(e))
        jid = sim.m.joint(f"{s0}_arm_joint{j + 1}")
        lo, hi = sim.m.jnt_range[jid.id]
        arm_j = f"joint{j + 1} ref {self.qref[s0][j]:.3f} actual {qa[j]:.3f} range [{lo:.3f}, {hi:.3f}]"
        return (f"{arm_j}; clock {W['t']:.1f}/{W['T'][-1]:.1f} s, base err {np.hypot(*(ref_b[:2] - pose[:2])) * 1e3:.1f} mm / "
                f"{abs(math.atan2(math.sin(ref_b[2] - pose[2]), math.cos(ref_b[2] - pose[2]))):.3f} rad, lift err {abs(ref_h - sim.lift_actual()) * 1e3:.1f} mm, "
                f"base speed {float(np.hypot(*sim.base.v[:2])):.3f} m/s, arm err {max(self._arm_err(s) for s in self.arms):.4f} rad, arm speed {self._arm_speed():.3f}")

    def _wb_settled(self):
        W, sim = self._wbs, self.sim
        pose = np.asarray(sim.ctrl_pose(), float)
        ref_b, ref_h = W["base"][-1], W["lift"][-1]
        return (float(np.hypot(*(ref_b[:2] - pose[:2]))) < WB_END_POS_M and abs(math.atan2(math.sin(ref_b[2] - pose[2]), math.cos(ref_b[2] - pose[2]))) < WB_END_YAW_RAD
                and abs(ref_h - sim.lift_actual()) < WB_END_LIFT_M and float(np.hypot(*sim.base.v[:2])) < WB_END_SPEED and abs(float(sim.base.v[2])) < WB_END_SPEED)

    def note_shield(self, cmd, safe, info):
        """the caller reports what the shield did to this skill's command (`cmd` = the Cmd built from `self.motion`, `safe` = the shield's output, `info` its info dict).  A shield that alters the
        command for SHIELD_STOP_TICKS consecutive ticks during the whole-body transit ends the skill: FAILED with code SHIELD_STOP (the base stops: the next command is zero)."""
        if self.state != "TRANSIT" or self._wbs is None:
            self._shield_n = 0
            return
        dv = float(np.linalg.norm((np.asarray(safe.twist, float) - np.asarray(cmd.twist, float)) / S.BS.V_STICK))
        dl = abs(float(safe.lift_v) - float(cmd.lift_v))
        hit = dv > SHIELD_STOP_NORM or dl > SHIELD_LIFT_STOP_MS
        if dv > 1e-3 or dl > 1e-3:
            self.shield_interventions += 1
        self._shield_n = self._shield_n + 1 if hit else 0
        if self._shield_n >= SHIELD_STOP_TICKS:
            self.info["shield"] = dict(label=str(info.get("label", "")), dv_norm=round(dv, 3), dlift=round(dl, 3), pose=[round(float(x), 3) for x in self.sim.ctrl_pose()])
            self._wbs = None
            self._fail("SHIELD_STOP", f"the shield stopped the whole-body transit (label {info.get('label', '')}, command altered by {dv:.2f} of full stick)")

    def _squeeze_q(self):
        """squeeze target: the grasp pose pushed on along the approach direction by `self.squeeze` metres (q_grasp + k (q_grasp - q_pre), k = squeeze / standoff), inside the joint limits."""
        out = {}
        for s in self.arms:
            qg = self.wp.q_grasp[s]
            qp = np.asarray(self.wp.plan.q[s]["pregrasp"], float)
            q = qg + (self.squeeze / float(self.wp.plan.grasp.get("standoff_m", PickCfg().standoff_m))) * (qg - qp)      # the plan's own pre-grasp -> grasp distance
            rng = AR.arm_desc("nero").joint_range(self.sim.m, s)
            out[s] = np.clip(q, rng[:, 0] + 0.01, rng[:, 1] - 0.01)
        return out

    def _step_nero(self, st, el):
        wp, sim = self.wp, self.sim
        single = wp.mode == "single"
        open_amt, shut = self._open_amt(), 0.0
        self._integrate_trim()
        self._monitor_box(st)
        if st in ("CLOSE", "HOLD"):                   # these states hold qref (no leg writes it): the integral trim still has to reach the controller
            self._write_ref()
        if st == "TRANSIT":
            self._slew_fingers(open_amt if single else shut)
            if wp.wb is not None:                                              # HPP whole body: base + lift + arm on the path clock
                if self._wbs is None:
                    self._begin_wb()
                end = self._advance_wb()
                if end and self._arrived(SETTLE_TOL) and self._wb_settled():
                    self._wbs = None
                    self.info["wb_track_max"] = dict(self.wb_track_max)
                    self.info["base_moved_m"] = round(float(np.hypot(*(np.asarray(sim.ctrl_pose()[:2]) - self.wb_base0[:2]))), 4)
                    self._begin_leg(wp.approach)
                    self._enter("APPROACH")
                elif self._wbs is not None and el > self._wbs["t_max"]:
                    why = self._wb_why()
                    self._wbs = None
                    self._fail("TIMEOUT", f"whole-body transit did not converge ({why})")
                return
            if self._leg is None:
                self._begin_leg(wp.transit)
            end = self._advance_leg(V_JOINT)
            if end and self._arrived(SETTLE_TOL, gate=self._gate("approach")):
                self._begin_leg(wp.approach)
                self._enter("APPROACH")
            elif el > T_MAX["TRANSIT"]:
                self._fail("TIMEOUT", "transit did not converge")
        elif st == "APPROACH":
            self._slew_fingers(open_amt if single else shut)
            end = self._advance_leg(V_LEG)
            if end and self._arrived(SETTLE_TOL, gate=self._gate("approach")):      # CLOSE is in the approach box (max of APPROACH, CLOSE)
                self._leg = None
                if single:
                    self._enter("CLOSE")
                else:
                    self.sep0 = None
                    self._leg = dict(target=self._squeeze_q())
                    self._enter("SQUEEZE")
            elif el > T_MAX["APPROACH"]:
                self._fail("TIMEOUT", "approach did not reach its goal")
        elif st == "CLOSE":                                   # single: the same settled-gap rule as the Piper path (65ca8a1)
            s = self.arms[0]
            self._slew_fingers(shut)
            g = self.gap(s)
            self.gap_hist.append(g)
            if len(self.gap_hist) > 12:
                self.gap_hist.pop(0)
            stalled = len(self.gap_hist) >= 12 and (max(self.gap_hist) - min(self.gap_hist)) < 0.0006
            if stalled:
                if g < NERO_NO_GRASP_GAP_M:
                    self._fail("NO_GRASP", f"fingers closed on nothing (gap {g*1000:.1f} mm)")
                elif el > 0.6:
                    self.info["gap_at_grip_mm"] = round(g * 1000, 1)
                    self.gap_closed = g
                    self.min_gap = g
                    self._begin_leg(wp.lift)
                    self._enter("LIFT")
            if self.state == "CLOSE" and el > T_MAX["CLOSE"]:
                self._fail("NO_GRASP", "close timed out")
        elif st == "SQUEEZE":                                 # bimanual: push both hands on by `squeeze`, let the force build 0.6 s, then lift
            tgt = self._leg["target"]
            self._slew_ref(tgt)
            if el > 0.6:
                self.sep0 = self._hand_sep()
                self._begin_leg(wp.lift)
                self._enter("LIFT")
        elif st == "LIFT":
            if single:
                self._slew_fingers(shut)
            end = self._advance_leg(V_LEG)
            self._slip_check()
            if self.state == "LIFT" and end and self._arrived(LIFT_ERR_TOL, gate=self._gate("lift_pose")):
                self.hold_t0 = sim.t
                self._enter("HOLD")
            elif self.state == "LIFT" and el > T_MAX["LIFT"]:
                self._fail("TIMEOUT", "lift did not reach the goal")
        elif st == "HOLD":
            if single:
                self._slew_fingers(shut)
            self._slip_check()

    def _lift_done(self):
        """z of every active hand within LIFT_TOL of the lift goal (x / y are NOT checked: a squeezed object keeps the hands short of the commanded squeeze depth)."""
        return all(abs(self.hs.hand_pose(self.ai[s])[0][2] - self.wp.goal_lift[s][0][2]) < LIFT_TOL for s in self.arms)

    def _hand_sep(self):
        if self.nero:                      # TCP (ee_grasp site) separation of the two hands
            m, d = self.sim.m, self.sim.d
            a = np.array([d.site_xpos[m.site(AR.arm_desc("nero").ee_site(s)).id] for s in SIDES])
            return float(np.linalg.norm(a[0] - a[1]))
        a = np.array([self.hs.hand_pose(0)[0], self.hs.hand_pose(1)[0]])
        return float(np.linalg.norm(a[0] - a[1]))

    def _bimanual_approach(self, el):
        """advance both hands to the planned squeeze pose (fingertips SQUEEZE m inside the ESTIMATED faces).  Done when each hand is within 4 mm of it, or when a hand has STALLED
        (< 3 mm/s over 0.5 s, i.e. the object blocks it) within SQUEEZE + 3 cm of it: contact is declared from proprioception (hand FK) only, no force sensor is assumed."""
        hs = self.hs
        done = True
        for s in self.arms:
            k = self.ai[s]
            p, _ = hs.hand_pose(k)
            g = self.wp.goal_grasp[s][0]
            hist = self._hist.setdefault(s, [])
            hist.append((self.sim.t, p.copy()))
            while len(hist) > 26:
                hist.pop(0)
            dist = float(np.linalg.norm(g - p))
            stalled = len(hist) >= 26 and float(np.linalg.norm(hist[-1][1] - hist[0][1])) / (hist[-1][0] - hist[0][0]) < 0.003 and dist < SQUEEZE + 0.03
            if dist < 0.004 or stalled:
                self.info.setdefault(f"contact_{s}_t", round(self.sim.t - self.t0, 2))
                self.info.setdefault(f"contact_{s}_residual_mm", round(dist * 1000, 1))
            else:
                done = False
        if done and el > 0.6:
            self.sep_contact = self._hand_sep()
            self._enter("SQUEEZE")

    def _slip_check(self):
        if self.wp.mode == "single":
            s = self.arms[0]
            g = self.gap(s)
            self.min_gap = g if self.min_gap is None else min(self.min_gap, g)
            if g < (NERO_SLIP_GAP_M if self.nero else 0.004):
                self._fail("SLIP", f"grip lost (gap {g*1000:.1f} mm)")
        else:
            sep = self._hand_sep()
            if self.sep0 is not None and sep < self.sep0 - 0.03:
                self._fail("SLIP", f"hands closed by {1000*(self.sep0-sep):.0f} mm during the lift (object dropped)")

    # ---------------------------------------------------------------- API
    def cancel(self):
        self.cancelled = True

    @property
    def done(self):
        return self.state in ("HOLD",) and self.hold_t0 is not None and (self.sim.t - self.hold_t0) >= HOLD_S

    def phase_info(self):
        return dict(state=self.state, elapsed_s=round(self.sim.t - self.t0, 2), fail=self.fail, gap_mm=None if self.gap_closed is None else round(self.gap_closed * 1000, 1))
