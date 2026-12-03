"""nero/contents/carry.py -- hidden-contents carry tasks under the segment certificate (step 2, user 11-01/11-02).  SIMULATION ONLY.

Tasks (scenes.py geometry; grasp points = the pot's, so the arms' pot grasp q is reused):
  tray  coffee tray with n mugs (hidden fill 0..250 ml each, hidden placement): lift 5 cm, carry 10 cm toward the robot, place on
        the counter.  (AgentChord's "setup coffee tray" places the tray 10 cm forward; +x 10 cm is out of the right arm's reach.)
  box   closed box with hidden contents (0.5..5 kg block, anywhere on the floor): lift 18 cm, carry 20 cm toward the robot over the
        shelf, lower 3 cm onto the shelf (top 15 cm above the counter).
Grasp: rigid weld of both claws to the object from t = 0 (ASSUMED, user 11-01: wrist cameras + low-level control handle grasping).
Controller: FL-MPC with the payload model on both arms (pan/handle_grasp.TwoCtl, share 0.5), torque box = config.tau_limit() (MJCF 100 Nm since USER 11-05; was 16 Nm MIT command range,
MEASURED-spec), payload mass = empty object + the belief's contents centre (the robot does not know the contents).

Segments and their STORED backups (phases fixed at admission; the only state used at trigger time is the claws' own pose, to
retrace to poses stored when the segment was admitted):
  lift     backup: stop, lower back to the lift start (object back on the counter), let go in place (weld off, retreat 5 cm)
  carry    backup: stop, return to the carry start, lower to the lift start, let go in place
  place    backup: stop, retrace place -> carry -> lift (back to the counter), let go in place
  release  weld off, open, claws retreat 5 cm outward.  No backup (letting go is not undoable): admitted by the static support row
           (proof under MODEL) plus the sampled worlds.
Unsafe set U (truth, checked every control step): torque saturation (|tau| >= config.tau_limit()), object tilt > 10 deg or drop, a mug tipped (> 20 deg) or off the tray, spill
(quasi-static surface-tilt proxy from the sim mug acceleration: (D/2) tan(phi) > freeboard; slosh NOT modelled), arm contact with the
environment or the object (gripper-tab contact allowed).
Claw load (vertical force vs (3 kg - gripper) g, twist) is RECORDED from the weld constraint wrench but is NOT in U by
default (strict_claw=True puts it in U): under the rigid weld the two position-tracking arms hold the object with a closed-chain
internal stress set by their tracking errors (11-02 diagnosis: ~19 N pull along the grasp line and 1.2-1.7 Nm twist in the air
with the payload feedforward OFF), so the measured claw wrench reflects the weld + controller, not the hidden contents.  The
claw limits enter the certificate through the static rows (model wrench of the commanded split, proof under MODEL).
USER 11-02 pm: the grasp is not our problem -> no claw rows anywhere (twist cap removed 11-19).
The claw wrench stays a logged diagnostic.  U above is arm/object-side: joint torque, object/mug tilt, drop, spill, collisions.
R (rest set): object resting on a support (speed < 5 mm/s, tilt < 3 deg), mugs upright (< 5 deg) on the tray, no U entry.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import time

import mujoco
import numpy as np
from world_model.v2.backends.episode_weld import set_weld

from world_model.v2.nero import adapters as A
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import gripper as G
from world_model.v2.robots.nero_arm import weldcontact as WC
from world_model.v2.backends.democ import kin as K
from world_model.v2.backends.scenes import pan as PS
from world_model.v2.backends.pan.handle_grasp import TwoCtl, _set_fingers
from world_model.v2.backends.carry import envelope as E
from world_model.v2.core.worlds import objects as OB
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.core import contracts as CT
from world_model.v2.core import registry as RG
from world_model.v2.core.config import config

_QD_MAX = np.radians(np.asarray(C.MANUAL["joint_speed_deg_s"], float))     # MEASURED/OFFICIAL: NERO manual joint speed [rad/s] (config.MANUAL)


def _hold_finger():
    from world_model.v2.backends.carry.nyu_hold import hold_finger_frac       # nyu 11-03: V-jaw opening over the whole tab depth (nyu_hold.hold_opening, theta 0.662 rad ASSUMED clearance 2 mm/side)
    return hold_finger_frac()


HOLD_FINGER = _hold_finger()

SIDES = ("left", "right")
DT = 0.005
TAU_PRESET = None      # None = config.tau_limit() (MJCF 100 Nm since USER 11-05)
CAP_FILE = E.CAP_FILE
PLANS = {   # ASSUMED (user-confirmed 11-02); (segment, common TCP delta [m])
    "tray": [("lift", (0, 0, 0.05)), ("carry", (-0.10, 0, 0)), ("place", (0, 0, -0.05))],
    "box": [("lift", (0, 0, 0.18)), ("carry", (-0.20, 0, 0)), ("place", (0, 0, -0.03))],
}
PLANS_EXTRA = {   # 11-05, not in PLANS (the 11-02 user-confirmed legacy set stays {tray, box}); use plan_moves(task)
    "pot": [("lift", (0, 0, 0.05)), ("carry", (-0.10, 0, 0)), ("place", (0, 0, -0.05))],   # ASSUMED: the tray's plan; destination = counter, 10 cm toward the robot (open user item, demos 11-01 sec. 4 item 4)
}


def plan_moves(task):
    """the scripted (legacy) segment list of a task: PLANS, or PLANS_EXTRA for the pot."""
    return PLANS[task] if task in PLANS else PLANS_EXTRA[task]
SEGS = ("lift", "carry", "place", "release")
A_BACKUP = 0.25            # ASSUMED backup peak acceleration [m/s^2] (half the nominal)
T_MIN = 0.6                # s, shortest move
RETREAT = 0.05             # m, release retreat
PATH_IK_TOL = 1e-4         # ASSUMED (11-03): pose-IK miss [m; rad norm] above which a commanded path counts as unreachable
PATH_MARGIN_MIN = 0.05     # ASSUMED (11-03): wanted joint-limit distance [rad] at every path waypoint (used by nyu_hold's path check)
PATH_NO_MARGIN = 9.0       # sentinel: no path planned in this window
U_TILT_OBJ, U_TILT_CUP, R_TILT_OBJ, R_TILT_CUP = 10.0, 20.0, 3.0, 5.0      # deg, ASSUMED thresholds
LID_SLIDE_M = 0.005        # ASSUMED (11-05, pot): lid xy shift relative to the pot beyond its rest position that counts as "lid slid" (U).  MODEL context: the 4 locating tabs leave ~1 mm of play
LID_OFF_Z = 0.01           # ASSUMED (11-05, pot): lid height above its rest height relative to the pot that counts as "lid off" (U)
U_OBJ_CLEAR_M = 0.005      # ASSUMED (USER 11-16 D9): object-world contact is in U; the load (object + what rides on it) must keep this clearance from every world geom it is not resting on / approaching a support top of
SUPPORT_APPROACH_DEG = 30.0   # ASSUMED: a separation (world nearest point -> load nearest point) within this angle of vertical (+z, load above) = resting on / approaching a support top (allowed)
_OBJ_WORLD_DMAX = 0.05        # only pairs closer than this [m] are evaluated (> U_OBJ_CLEAR_M)


_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)


def _box_sat(d, m, w, l):
    """(separating-axis gap, unit axis from box w toward box l) of two boxes: max over the 15 SAT axes of |a.(c_l - c_w)| - r_w(a) - r_l(a)
    (> 0 apart; <= 0 overlapping, then -penetration along the least-penetration axis).  Lower bound on the true distance."""
    Rw, Rl = d.geom_xmat[w].reshape(3, 3), d.geom_xmat[l].reshape(3, 3)
    hw, hl = m.geom_size[w], m.geom_size[l]
    dc = d.geom_xpos[l] - d.geom_xpos[w]
    axes = [Rw[:, i] for i in range(3)] + [Rl[:, i] for i in range(3)]
    axes += [np.cross(Rw[:, i], Rl[:, j]) for i in range(3) for j in range(3)]
    best, bn = -np.inf, np.array([0.0, 0.0, 1.0])
    for a in axes:
        na = float(np.linalg.norm(a))
        if na < 1e-6:
            continue
        a = a / na
        gap = abs(float(a @ dc)) - float(np.abs(a @ Rw) @ hw) - float(np.abs(a @ Rl) @ hl)
        if gap > best:
            best, bn = gap, a * (1.0 if float(a @ dc) >= 0 else -1.0)
    return best, bn


def _face_axis(d, m, w, l):
    """unit axis from world geom w toward load geom l when no contact normal is available (touching / overlapping, non box-box pair):
    plane w -> its normal; box w -> the face normal of w along which l's centre lies farthest (offset / half size, the face l sits on);
    otherwise the centre-to-centre direction.  Same role as the SAT axis of _box_sat (support test only: n_z >= cos(SUPPORT_APPROACH_DEG))."""
    Rw = d.geom_xmat[w].reshape(3, 3)
    if int(m.geom_type[w]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
        return Rw[:, 2].copy()
    dc = d.geom_xpos[l] - d.geom_xpos[w]
    if int(m.geom_type[w]) == _BOX:
        loc = Rw.T @ dc
        k = int(np.argmax(np.abs(loc) / np.maximum(m.geom_size[w], 1e-9)))
        return Rw[:, k] * (1.0 if loc[k] >= 0 else -1.0)
    nd = float(np.linalg.norm(dc))
    return dc / nd if nd > 1e-12 else np.array([0.0, 0.0, 1.0])


LID_TILT_DEG = U_TILT_OBJ  # ASSUMED (11-05, pot): lid tilt relative to the pot that counts as "lid off" (U), = the object tilt threshold
R_SPEED = 0.005            # m/s
SPILL_TAU = 0.025          # s, low-pass on the mug acceleration (spill proxy)


PLANNERS = tuple(RG.PLANNERS)         # one list: core/registry.PLANNERS (scripted, closed_chain, hpp)

def resolve_planner(planner=None):
    """which plan the contents carry executes / is admitted on.  None -> env BIMANUAL_PLANNER (default "closed_chain" = stack/planners/closed_chain.py: SRS IK +
    TOPP-RA, planned joint references, an unreachable path is refused before it runs); "scripted" = the legacy PLANS + continuation IK, kept to reproduce old runs; "hpp" = planners/hpp_planner (whole-body, runs through executor.run_segments only).
    Every carry task gets closed_chain unless "scripted" is asked for (argument or env); where closed_chain cannot plan, the task is refused at planning (PlanRefused)."""
    p = config().planner if planner is None else planner
    if p not in PLANNERS:
        raise ValueError(f"planner must be one of {PLANNERS}, got {p!r}")
    return p


CARRY_PLANNERS = ("scripted", "closed_chain")   # the planners the carry episode, its phases and the static admission can run


def carry_planner(planner=None):
    """resolve_planner for the carry episode and the static admission: they run closed_chain or scripted only.  Any other registered planner (hpp:
    planners/hpp_planner.HPPPlanner, a whole-body plan run through executor.run_segments) is refused here with a clear error, never replaced."""
    p = resolve_planner(planner)
    if p not in CARRY_PLANNERS:
        raise ValueError(f"planner {p!r} is not run by the carry episode / static admission (they run {CARRY_PLANNERS}); "
                         f"plan with core.registry PLANNERS[{p!r}] and run the plan with executor.run_segments")
    return p


PHYS_DEFAULT = "config.carry_physics"      # sentinel: take fric_comp / weld_solref from config.carry_physics() (item 6)


class LeverCtl(TwoCtl):
    """FL-MPC with a LEVER-split payload feedforward (11-02; new variant, TwoCtl and FL-MPC unchanged).  TwoCtl's 50/50 split
    puts half the load at the COM on EACH claw, i.e. each claw is commanded the moment of half the weight about itself (an internal
    twist of the object a real claw cannot hold: 1.2 Nm per claw for a 1.3 kg tray).  Here each arm's feedforward is the wrench of
    envelope.lever_split for the robot's NOMINAL load (empty object + the belief's contents centre) at a = 0:
        bias_extra_i = J_i^T [F_i; T_i]   (J_i = 6 x 7 TCP-site Jacobian)
        M_extra_i    = clip(alpha_i, 0, 1) M_nom J_p,i^T J_p,i    (point mass share at the TCP; rotational inertia dropped)
    MODEL: the object pose comes from the sim (= the claws' FK under the weld)."""

    def __init__(self, m, hold_q, tau_vec, obj_id, grips, mass, c_rel_nom, sites, **kw):
        super().__init__(m, hold_q, tau_vec, obj_id, grips, mass, share=0.5, **kw)
        self.c_rel_nom = np.asarray(c_rel_nom, float)            # nominal total COM in the obj frame, about obj_ref
        self.sites = sites
        self.ref = m.site("obj_ref").id

    def terms(self, d):
        m = self.m
        R = d.xmat[self.pan].reshape(3, 3)
        o = d.site_xpos[self.ref].copy()
        S = self.mass * (R @ self.c_rel_nom)
        acc = -np.asarray(m.opt.gravity, float)
        p = {s: d.site_xpos[self.sites[s]].copy() for s in SIDES}
        FL, TL, FR, TR = E.lever_split(self.mass, acc, S, o, p["left"], p["right"])
        out = {}
        for s, dofs, Fi, Ti in (("left", self.ld, FL, TL), ("right", self.rd, FR, TR)):
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, self.sites[s])
            Jp, Jr = jp[:, dofs], jr[:, dofs]
            al = float(np.clip(Fi[2] / max(self.mass * acc[2], 1e-9), 0.0, 1.0))
            out[s] = (al * self.mass * Jp.T @ Jp, Jp.T @ Fi + Jr.T @ Ti)
        return out

    def tau(self, d):
        if not self.on:
            return super().tau(d)
        mujoco.mj_forward(self.m, d)
        return self._fl(d, self.terms(d))

    def _fl(self, d, t):
        """basic FL-MPC step (flmpc_basic) with the payload terms t[side] = (M_extra, bias_extra)."""
        te, ti, ok = self.fl.step(self.m, d, self.lq, self.ld, self.rq, self.rd, self.qe_ref, getattr(self, "qe_vref", self.z),
                                  self.qi_ref, getattr(self, "qi_vref", self.z),      # 11-17: planned reference velocity [rad/s] (zeros when unset / legacy)
                                  self.pairs(d), M_ego_extra=t["left"][0], bias_ego_extra=t["left"][1],
                                  M_int_extra=t["right"][0], bias_int_extra=t["right"][1])
        self.n_infeasible += int(not ok)
        self.n_fallback += int(bool(self.fl.last_fallback))
        return te, ti


FRIC_COMP = dict(f=0.3, v_s=0.02, ki=8.0, i_max=0.6, kp=5.0)     # ASSUMED gains (11-02 test: box tilt 18.7 -> 1.85 deg)
# 11-02 (new, opt-in): joint friction compensation + integral action, added AFTER FL-MPC (mpc_fl.py unchanged).
#   tau_add = f tanh(qdot_cmd / v_s) + ki * int(q_cmd - q) dt (clamped to +-i_max) + kp (q_cmd - q);  total clipped to the torque box.
#   Why: FL-MPC's model has no joint friction and the wrists have tiny inertia, so its torque per rad of wrist error is ~1 Nm/rad while
#   the MJCF frictionloss is 0.3 Nm (config.ASSUMED) -> the wrists (j5, j6) stall 0.2-0.28 rad off the reference and the welded object
#   tilts 10-15 deg (11-02 diagnosis, box 0.59 kg: commanded orientation constant; same with one claw welded or the payload ff off).
#   f = the MJCF frictionloss (MODEL of the sim; the real NERO friction is not known: ASSUMED for hardware).  These torques are not in
#   the static torque row (<= f + i_max = 0.9 Nm per joint, inside the u <= 0.9 margin of 1.6 Nm).


COOP = dict(L=0.19, lam=1e-3, gain=1.0)    # L = orientation weight [m] (~ half the claw spacing); lam = damping of J^+ (MODEL)
# 11-02 (new, opt-in): cooperative layer for the welded closed chain (FL-MPC unchanged; same 5 ms control step, same torque box).
#   Why: each arm tracks its own joint reference stiffly.  Under the weld the claws cannot move relative to each other, so any
#   DIFFERENCE between the two arms' tracking errors cannot be corrected and FL-MPC's gains (and the friction wrapper's integral) turn
#   it into internal force / twist (11-02: 1.33-2.2 Nm measured twist in admitted cells vs 1.3 Nm cap).
#   What: every step, map each claw's joint error to a 6-D claw error e_i = J_i (q_cmd,i - q_i) (encoders + FK only), fit ONE rigid
#   object motion u = (dp, dtheta) about the claw midpoint o by weighted least squares (e_i ~ A_i u, A_i = [[I, -[p_i - o]x], [0, I]],
#   orientation rows weighted by L), and remove the remainder (the internal part e_i - A_i u) from both arms' references:
#   q_ref,i <- q_ref,i - J_i^+ e_int,i (whole horizon).  The arms then correct only the shared object error, together.
#   Only while both welds are on; the joint null-space error (posture) is untouched.


def move_time(dist, a):
    """smoothstep: peak acceleration 6 d / T^2 = a."""
    return max(T_MIN, float(np.sqrt(6.0 * max(dist, 1e-9) / a)))


def commanded_accel(dist, a_plan):
    """11-03 item 10.  The move time is max(T_MIN, sqrt(6 d / a_plan)); the smoothstep TCP path has peak acceleration 6 d / T^2 (MODEL, exact for the
    straight-line smoothstep), which equals a_plan only when T_MIN does not bind.  -> dict(T, a_plan, a_cmd_peak, clamped)."""
    T = move_time(dist, a_plan)
    a_cmd = 6.0 * float(dist) / (T * T)
    return dict(T=round(T, 4), a_plan=float(a_plan), a_cmd_peak=round(a_cmd, 5), clamped=bool(T > np.sqrt(6.0 * max(dist, 1e-9) / a_plan) + 1e-12))


def _tilt_deg(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


class CarryEpisode(CT.Episode):
    executor = None        # the phase / segment loop (a module with run_phases, run_segments); None = core/registry.EXECUTOR.  A caller may set its own.

    def __init__(self, world, a_plan=E.A_NOM, m_hat=None, share=0.5, ctl="lever", strict_claw=False,
                 fric_comp=PHYS_DEFAULT, coop=None, weld_solref=PHYS_DEFAULT, planner=None, wp=None, base="", goal_support="", hold_q=None, start=None, claw_open=1.0):
        """start (11-20 B4): "held" = today's episode (the claws on the world's tabs, both welds on, the payload model on).  "free" = the grasp is part of the plan: the arms at their pre-grasp travel pose
        (`hold_q` when given, else approach.TUCKED_Q), the claws at opening fraction `claw_open` (default 1 = fully open), both welds OFF, the payload model off, the object resting on its start support (latched), the load-state U rows
        (object tilt / drop, cups, lid, object-world clearance) not armed until `set_hold` (the arm / base / torque rows are).  None (default) = "free" iff `wp` has a grasp step, else "held" (byte-identical
        to before for every plan without a grasp step).  `grasped` = the weld state; set_hold(hq) closes the grasp; `set_claws(frac, T)` ramps the claw command.
        hold_q (11-19): {side: q7} the arms' start pose; None (default) = nyu_hold.hold_pose(world) (claws on the world's tabs; GraspUnreachable if there is none).  Geometry-only callers (adapters/base_sweep._episode: base pose, object box, goal) pass a pose because they never read the arms.
        base="" (default): the fixed-base scene, every path bit-identical to before.  base="swerve" (table-behind tasks, 11-09): the swerve-base scene with
        the second table (nero/base/scene.build_spec), `self.sb` = SwerveBase, `self.driver` = base/drive.BaseDriver (step hook), base U flags in _check
        (base/monitors.py), `base_move(ref)` runs a route.  goal_support="counter2" (needs base="swerve"): in_R / the drop check read that support."""
        if base not in ("", "swerve"):
            raise ValueError(f"base must be '' or 'swerve', got {base!r}")
        if goal_support not in ("", "counter2", "bookcase_l1") or (goal_support and base != "swerve"):
            raise ValueError(f"goal_support {goal_support!r} needs base='swerve' (and is '', 'counter2' or 'bookcase_l1')")
        if start is None:
            start = "free" if (wp is not None and getattr(wp, "grasp", ())) else "held"
        if start not in ("held", "free"):
            raise ValueError(f"start must be 'held' or 'free', got {start!r}")
        self.start, self.grasped = start, start == "held"
        self.check_world = None                                 # 11-20 G5: None = plan_inputs() reads the run world (truth); a GeomWorld (geometry mode) = the planning inputs / plan key come from the measured set; physics keeps `world`
        self.world_run, self.world_plan = world, None           # the run world; the planning world after set_hold (base at the pre-grasp end pose; None before the grasp)
        self.base, self.goal_support = base, goal_support
        self.sb = self.driver = self.bmon = None
        self.step_hooks = []                                    # per-step callbacks hook(ep), run at the end of _step (see _step)
        self.planner = carry_planner(planner)                 # "closed_chain" (default) | "scripted"
        self.wp = wp                                            # 11-05 opt-in: closed_chain.WaypointPlan written by the proposer (stack/proposer/compile.py); None = the default plan
        if wp is not None:
            if planner == "scripted":
                raise ValueError("planner='scripted' with a waypoint plan: a waypoint plan is planned by closed_chain only (pass planner=None or 'closed_chain')")
            self.planner = "closed_chain"                       # a waypoint plan (planner None / closed_chain) is planned by the closed-chain planner only
        self.cc = None                                          # closed_chain plan being executed (set by the planner / executor)
        # 11-03 item 6: PHYS_DEFAULT -> config.carry_physics() (fric_comp=True + stiff weld);
        # an explicit None / False / value is honoured as before.
        cp = C.carry_physics()
        fric_comp = cp["fric_comp"] if isinstance(fric_comp, str) and fric_comp == PHYS_DEFAULT else fric_comp
        weld_solref = cp["weld_solref"] if isinstance(weld_solref, str) and weld_solref == PHYS_DEFAULT else weld_solref
        if isinstance(world, SC.TrayWorld):
            kind = "tray"
        elif isinstance(world, SC.PotWorld):
            kind = "pot"
        elif isinstance(world, SC.BoxWorld):
            kind = "box"
        else:
            raise ValueError(f"world {type(world).__name__} is neither a tray, pot nor box world: the carry has no object for it")
        if kind == "box" and getattr(world, "box_outer", None) is None:
            raise ValueError("box world without box_outer: the crate size is required (no default crate)")
        self.world, self.task = world, kind
        self.a_plan, self.strict_claw = float(a_plan), bool(strict_claw)
        if base == "swerve":
            from world_model.v2.backends.scenes import base_scene as BS            # late: base.scene imports contents.scenes (not carry)
            spec = BS.build_spec(world)
        else:
            spec = SC.build_spec(world)
        for s in SIDES:
            spec.add_equality(name=f"weld_{s}", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                              name1=f"{s}_arm_gripper_base", name2="obj", active=False)
        m = self.m = PS.apply_sim_defaults(spec.compile())
        m.opt.timestep = DT
        self.weld_solref = None if weld_solref is None else tuple(float(x) for x in weld_solref)
        if self.weld_solref is not None:      # 11-02 opt-in: stiffer weld (MuJoCo default solref 0.02 s lets the "rigid" weld bend 2-3 deg)
            for s in SIDES:
                m.eq_solref[m.equality(f"weld_{s}").id] = self.weld_solref
        d = self.d = mujoco.MjData(m)
        SC.settle(m, d, 0.5)                                   # objects at rest, arms at their initial pose
        from world_model.v2.backends.carry import nyu_hold as NH
        if start == "free":                                    # 11-20 B4: no hold solve (the grasp may be unreachable at the scene base pose); arms at the travel pose, claws open
            if hold_q is None:
                AP = RG.planner_module("approach")
                hold_q = AP.tucked_q()
            hq = {s: np.asarray(hold_q[s], float) for s in SIDES}
        else:
            hq = NH.hold_pose(world) if hold_q is None else {s: np.asarray(hold_q[s], float) for s in SIDES}                           # 11-19: claws on THIS world's tabs (was the nominal capture's W0_liftoff); GraspUnreachable -> the caller refuses
        self.addr = {s: A.arm_addrs(m, s)[0] for s in SIDES}
        self.dofs = {s: A.arm_addrs(m, s)[1] for s in SIDES}
        for s in SIDES:
            d.qpos[self.addr[s]] = hq[s]
            _set_fingers(m, d, s, float(claw_open) if start == "free" else HOLD_FINGER)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        A.disable_arm_servos(m)
        for s in SIDES:                                        # fingers stay open (the weld carries the load)
            a = m.actuator(f"{s}_arm_gripper_pos").id
            d.ctrl[a] = G.open_frac_to_ctrl(float(claw_open) if start == "free" else HOLD_FINGER)
        self.obj = m.body("obj").id
        self.gb = {s: m.body(f"{s}_arm_gripper_base").id for s in SIDES}
        self.site = {s: m.site(f"{s}_arm_ee_grasp").id for s in SIDES}
        self.weld_id = {s: m.equality(f"weld_{s}").id for s in SIDES}
        self.wc = WC.WeldContacts(m, "obj", self.weld_id, SIDES)      # 11-03: gripper<->object contacts off while that gripper is welded (nyu only)
        if start == "held":
            for s in SIDES:
                self.weld(s, True)
        self.truth0 = SC.object_truth(m, d)
        self.z0 = float(d.xpos[self.obj][2])                   # resting height on the counter
        self.spec_obj = OB.coffee_tray(world.n_cups) if self.task == "tray" else (SC.pot_spec(world=world) if self.task == "pot" else OB.boxed(outer=world.box_outer))
        cont = self.spec_obj.contents
        self.m_hat = 0.5 * (cont.m_lo + cont.m_hi) if m_hat is None else float(m_hat)
        self.m_nom = float(self.truth0["empty_mass"] + self.m_hat)
        self.tau_lim = C.tau_limit(TAU_PRESET)
        q0 = {s: d.qpos[self.addr[s]].copy() for s in SIDES}
        hold = {s: q0[s].tolist() for s in SIDES}
        self.ctl_kind = ctl
        if ctl in ("lever", "coopimp"):
            P = cont.P
            c_c = P.mean(0)                                        # belief contents centre (obj frame)
            c_nom = (self.truth0["empty_mass"] * np.asarray(self.truth0["empty_com"]) + self.m_hat * c_c) / self.m_nom
            if ctl == "coopimp":                                   # 11-03 opt-in: object-level impedance (coop_imp.py)
                from world_model.v2.backends.carry.coop_imp import CoopImpCtl
                self.ctl = CoopImpCtl(m, hold, self.tau_lim, self.obj, self.gb, self.m_nom, c_nom, self.site)
            else:
                self.ctl = LeverCtl(m, hold, self.tau_lim, self.obj, self.gb, self.m_nom, c_nom, self.site)
        else:                                                      # "share": pan/handle_grasp.TwoCtl, half the load at the COM
            self.ctl = TwoCtl(m, hold, self.tau_lim, self.obj, self.gb, self.m_nom, share=share)
        self.ctl.on = start == "held"                          # free start: no payload model until the grasp
        self.NP, self.FDT = self.ctl.fl.NP, self.ctl.fl.DT
        self.q0 = q0
        self.F_cap = (E.PAYLOAD_KG - float(m.body_subtreemass[self.gb["left"]])) * OB.G
        geom_body = lambda g: m.body(m.geom_bodyid[g]).name or ""
        self.arm_g = {g for g in range(m.ngeom) if geom_body(g).startswith(("left_arm", "right_arm"))}
        self.grip_g = {g for g in self.arm_g if any(k in geom_body(g) for k in ("gripper", "finger"))}
        self.cups = [m.body(f"cup{i}").id for i in range(world.n_cups)] if self.task == "tray" else []
        xy, fills = world.layout() if self.task == "tray" else ([], [])
        self.freeboard = [world.cup_H - (SC.CUP_BOT + f / (SC.WATER * np.pi * SC.CUP_RIN ** 2)) for f in fills]
        self.carried = {self.obj} | set(self.cups) | ({m.body("contents").id} if self.task in ("box", "pot") else set()) \
            | ({m.body("lid").id} if self.task == "pot" and world.lid else set())
        self.lid = m.body("lid").id if (self.task == "pot" and world.lid) else None
        self.u_obj = True                                                          # USER 11-16 D9: the object-world clearance row is always in U
        self._ow_pairs = self._obj_world_pairs()
        self._ow_support = frozenset()                                             # USER 11-17 landing-support exemption (latched at the last weld-off)
        self.lid_rest = self._lid_rel() if self.lid is not None else None          # (xy shift ref, z ref) of the lid in the obj frame at rest
        self.fc = dict(FRIC_COMP, **fric_comp) if isinstance(fric_comp, dict) else (dict(FRIC_COMP) if fric_comp else None)
        if self.fc is not None and ctl == "coopimp":
            # USER 11-03: under coopimp drop the wrapper's joint-level kp/ki terms (they fight the object-level impedance);
            # the Coulomb term f*tanh(v/v_s) stays.
            self.fc = dict(self.fc, kp=0.0, ki=0.0)
        self.e_int = {s: np.zeros(7) for s in SIDES}
        self.coop = dict(COOP, **coop) if isinstance(coop, dict) else (dict(COOP) if coop else None)
        self.k = 0
        self.paths = {s: [] for s in SIDES}
        self.path_log = []                                     # every _add_path: side, t0, IK miss (last / max over waypoints), min joint margin [rad]
        self.stored = {}                                       # stored TCP poses (admission-time), per segment start
        self.reset_track()
        self._acc = {b: np.zeros(3) for b in self.cups}
        self._vprev = {b: np.zeros(3) for b in self.cups}
        self.z_drop_ref = self.z0
        if base == "swerve":
            self._init_base()
        if start == "free":
            self._latch_support()                              # the object rests on its start support (no weld is on): the landing support is the world geoms it touches now
            self._obj_p0 = d.xpos[self.obj].copy()             # for the object shift recorded at the grasp

    def _init_base(self):
        """swerve base: controller, driver (step hook), U-flag monitors; goal support top (MODEL: scene.support_tops_behind)."""
        from world_model.v2.backends.scenes import base_scene as BS
        from world_model.v2.robots.yor_base import drive as DR
        from world_model.v2.robots.yor_base import monitors as MON
        from world_model.v2.robots.yor_base import swerve as SW
        m = self.m
        self.sb = SW.SwerveBase(m, self.d)
        from world_model.v2.controllers import base_mpc as BMPC
        self.driver = DR.BaseDriver(self, self.sb, BMPC.MPCFollower)          # the base MPC drives every route (USER 2026-12-03 "make MPC the default")
        self.bmon = MON.BaseMonitors(m, self.sb, self.arm_g, self.carried)
        self.support_geoms = {n: m.geom(n).id for n in ("counter", "counter2", "bookcase_l1_floor") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0}
        if self.goal_support:
            tops = BS.support_tops_behind(self.world)
            # a drop = below the start resting height, or below the goal support's resting height when that is lower (counter2 = counter height, MODEL)
            self.z_drop_ref = self.z0 + min(0.0, tops[self.goal_support]["top"] - tops["counter"]["top"])

    def _obj_world_pairs(self):
        """(world geom, load geom) pairs of the object-world clearance row (USER 11-16 D9).  Load = every collidable geom of the carried bodies
        (obj, mugs, contents, lid) and of their descendants.  World = every other collidable geom outside the robot's kinematic tree (arms, base, gripper)."""
        m = self.m
        def is_load(b):
            while b > 0:
                if b in self.carried:
                    return True
                b = int(m.body_parentid[b])
            return False
        robot_roots = {int(m.body_rootid[m.geom_bodyid[g]]) for g in self.arm_g}
        load, world = [], []
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            b = int(m.geom_bodyid[g])
            if g in self.arm_g or (int(m.body_rootid[b]) in robot_roots and int(m.body_rootid[b]) != 0):
                continue
            (load if is_load(b) else world).append(g)
        self._ow_load = load
        pairs = [(w, l) for w in world for l in load]
        self._ow_w = np.array([w for w, _ in pairs], int)
        self._ow_l = np.array([l for _, l in pairs], int)
        return pairs

    def _obj_world_check(self, t):
        """min clearance over the NOT-allowed (load, world) pairs closer than _OBJ_WORLD_DMAX; allowed = load above a support top (separation within SUPPORT_APPROACH_DEG of +z)."""
        m, d, tr = self.m, self.d, self.track
        gx, rb = d.geom_xpos, m.geom_rbound
        cosl = np.cos(np.radians(SUPPORT_APPROACH_DEG))
        fromto = np.zeros(6)
        best, bp = np.inf, None
        cons = None
        if not self._ow_pairs:
            return
        far = (rb[self._ow_w] > 0) & (rb[self._ow_l] > 0) & \
              (np.linalg.norm(gx[self._ow_w] - gx[self._ow_l], axis=1) > rb[self._ow_w] + rb[self._ow_l] + _OBJ_WORLD_DMAX)      # bounding spheres farther apart than distmax (planes: rbound 0, never skipped)
        for i in np.flatnonzero(~far):
            w, l = self._ow_pairs[i]
            if w in self._ow_support:                                                  # USER 11-17: the landing support of a released load
                continue
            dist = mujoco.mj_geomDistance(m, d, w, l, _OBJ_WORLD_DMAX, fromto)
            if dist >= _OBJ_WORLD_DMAX:
                continue
            if dist == 0.0 and m.geom_type[w] == _BOX == m.geom_type[l]:
                # MuJoCo's convex distance (GJK) returns exactly 0 with garbage nearest points for some box-box configurations although the boxes
                # are apart (seen: a box wall 4.5 mm above the counter).  Fallback = separating-axis gap (a lower bound on the distance, exact for face-face) + its axis.
                dist, n = _box_sat(d, m, w, l)
                if dist >= _OBJ_WORLD_DMAX:
                    continue
                if n[2] >= cosl:
                    continue
            elif dist <= 0.0:                                                          # degenerate fromto: use the contact normal (geom1 -> geom2)
                n = None
                for c in d.contact[:d.ncon]:
                    if int(c.geom1) == w and int(c.geom2) == l:
                        n = np.array(c.frame[:3])
                        break
                    if int(c.geom1) == l and int(c.geom2) == w:
                        n = -np.array(c.frame[:3])
                        break
                if n is None and m.geom_type[w] == _BOX == m.geom_type[l]:               # no matching contact entry (contacts lag the geom poses by a step): SAT axis
                    _, n = _box_sat(d, m, w, l)
                if n is None:                                                          # owner fix 11-16 (K5a): non box-box pair, no contact entry
                    n = _face_axis(d, m, w, l)                                         # (seen: pan_bottom cylinder resting on the counter, dist -0.0)
                if n is not None and n[2] >= cosl:
                    continue
            else:
                v = fromto[3:] - fromto[:3]
                if v[2] >= cosl * np.linalg.norm(v):
                    continue
            if dist < best:
                best, bp = dist, (w, l)
        if best < tr["obj_world_clear_min"]:
            tr["obj_world_clear_min"] = float(best)
        if best < U_OBJ_CLEAR_M:
            w, l = bp
            self._viol("obj_world", t, load=m.geom(l).name or m.body(m.geom_bodyid[l]).name, other=m.geom(w).name or m.body(m.geom_bodyid[w]).name, dist=best)

    def _lid_rel(self):
        """lid position in the obj frame (m) and its tilt relative to the pot (deg)."""
        d = self.d
        Ro = d.xmat[self.obj].reshape(3, 3)
        rel = Ro.T @ (d.xpos[self.lid] - d.xpos[self.obj])
        return rel, _tilt_deg(Ro.T @ d.xmat[self.lid].reshape(3, 3))

    def physics_flags(self):
        """the physics switches this episode ran with (carried by every record, 11-03 items 5, 6, 8, 9)."""
        return dict(fric_comp=self.fc is not None, weld_solref=self.weld_solref,
                    arm_arm_collide=True, coop_sensor="joint_torque_estimate",
                    coop_fric="fixed", gripper=C.GRIPPER,
                    fc_kp_ki=(None if self.fc is None else (self.fc["kp"], self.fc["ki"])),
                    coop_f_sq=(C.coop_f_sq() if self.ctl_kind == "coopimp" else None),
                    u_obj_world=U_OBJ_CLEAR_M)        # USER 11-16 D9 clearance [m] (ASSUMED)

    # ---------------- weld / state ----------------
    def weld(self, s, on):
        i, m, d = self.weld_id[s], self.m, self.d
        set_weld(m, d, i, on)
        self.wc.set(s, bool(on), d)
        self._latch_support()

    def claw_frac(self):
        """the claw COMMAND as an opening fraction (1 = open): mean over the two claws of 1 - ctrl / nut travel."""
        a = [self.m.actuator(f"{s}_arm_gripper_pos").id for s in SIDES]
        return float(np.mean([1.0 - float(self.d.ctrl[i]) / G.closed_ctrl() for i in a]))

    def set_claws(self, frac, T):
        """11-20 B4: ramp the claw command of both claws linearly from its present value to opening fraction `frac` (1 = open, 0 = closed) over T seconds, stepping the simulation (the arms keep
        their references).  T <= 0: set at once (no step)."""
        a = {s: self.m.actuator(f"{s}_arm_gripper_pos").id for s in SIDES}
        f0 = {s: 1.0 - float(self.d.ctrl[a[s]]) / G.closed_ctrl() for s in SIDES}
        n = int(round(float(T) / DT))
        if n <= 0:
            for s in SIDES:
                self.d.ctrl[a[s]] = G.open_frac_to_ctrl(float(frac))
            return
        for i in range(1, n + 1):
            u = i / n
            for s in SIDES:
                self.d.ctrl[a[s]] = G.open_frac_to_ctrl(f0[s] + (float(frac) - f0[s]) * u)
            self._step()

    def set_hold(self, hq, world_plan=None):
        """11-20 B4: close the grasp at the CURRENT pose: both welds on (the relative pose at this instant), the payload model on, the load-state rows armed, the claw command frozen where the jaws stopped;
        `hq` = the NOMINAL hold pose {side: q (7,)} of the plan (stored as `q0`, so the certified plan key binds: plan_inputs() / closed_chain() use it); `world_plan` = the planning world (base at the pre-grasp
        end pose; default: closed_chain.planning_world(world_run, wp)).  The measured residual q - hq is the caller's record."""
        for s in SIDES:
            a = self.m.actuator(f"{s}_arm_gripper_pos").id
            self.d.ctrl[a] = G.open_frac_to_ctrl(G.opening_frac(self.m, self.d, s))       # the jaws stay where they stopped
        for s in SIDES:
            self.weld(s, True)
        self.ctl.on = True
        self.grasped = True
        self._acc = {b: np.zeros(3) for b in self.cups}
        self._vprev = {b: np.zeros(3) for b in self.cups}
        self.q0 = {s: np.asarray(hq[s], float).copy() for s in SIDES}
        if world_plan is None and self.wp is not None and getattr(self.wp, "grasp", ()):
            CCP = RG.planner_module("closed_chain")
            world_plan = CCP.planning_world(self.world_run, self.wp)
        self.world_plan = world_plan if world_plan is not None else self.world_run

    def task_name(self):
        """the full task name (tasks.py) of this episode: the TaskDef of the same kind and goal support (the episode's own `task` is the object kind)."""
        from world_model.v2.core import tasks as TK
        cand = [(n, td) for n, td in TK.TASKS.items() if getattr(td, "base", "") and td.kind == self.task and td.goal_support == self.goal_support]
        if len(cand) > 1:                                      # tasks of one kind and goal support (box_bookcase, box_bookcase_v2) differ by world_kw: the one whose every field the world has
            fit = [(n, td) for n, td in cand if all(getattr(self.world, k, None) == v for k, v in td.world_kw)]
            cand = sorted(fit, key=lambda t: -len(t[1].world_kw)) or cand
        return cand[0][0] if cand else self.task

    def plan_inputs(self):
        """closed_chain.PlanInputs of a plan with a grasp step: the PLANNING world (base at the pre-grasp end pose) and the hold pose of the planned grasp, exactly what compile / Rule 1 key on
        (inputs_for_world).  Independent of the arms' present pose (before the grasp they are at the travel pose)."""
        CCP = RG.planner_module("closed_chain")
        return CCP.inputs_for_world(self.task_name(), self.world_run if self.check_world is None else self.check_world, self.wp)

    def tcp_error(self, q_hold):
        """11-20 B4: the claws' present TCP pose against the TCP pose of `q_hold` at the SAME base pose (forward kinematics of the model; encoders + FK only).
        -> dict(tcp_err_mm, tcp_err_deg (max over the two claws), q_residual_inf [rad], per_side)."""
        m = self.m
        d2 = mujoco.MjData(m)
        d2.qpos[:] = self.d.qpos
        mujoco.mj_kinematics(m, d2)
        act = {s: (d2.site_xpos[self.site[s]].copy(), d2.site_xmat[self.site[s]].reshape(3, 3).copy()) for s in SIDES}
        qres = max(float(np.max(np.abs(self.d.qpos[self.addr[s]] - np.asarray(q_hold[s], float)))) for s in SIDES)
        for s in SIDES:
            d2.qpos[self.addr[s]] = np.asarray(q_hold[s], float)
        mujoco.mj_kinematics(m, d2)
        per = {}
        for s in SIDES:
            p, R = act[s]
            Rt = d2.site_xmat[self.site[s]].reshape(3, 3)
            ang = float(np.degrees(np.arccos(np.clip((np.trace(Rt.T @ R) - 1.0) / 2.0, -1.0, 1.0))))
            per[s] = dict(mm=1e3 * float(np.linalg.norm(p - d2.site_xpos[self.site[s]])), deg=ang)
        return dict(tcp_err_mm=max(v["mm"] for v in per.values()), tcp_err_deg=max(v["deg"] for v in per.values()), q_residual_inf=qres, per_side=per)

    def _latch_support(self):
        """USER 11-17: latch the landing support when the LAST weld goes off = the world geoms in contact with the load now; cleared on re-grasp."""
        if any(self.d.eq_active[self.weld_id[s]] for s in SIDES) or not getattr(self, "_ow_pairs", None):
            self._ow_support = frozenset()
            return
        if self._ow_support:
            return
        load, d = set(self._ow_load), self.d
        sup = set()
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in load and g2 not in load:
                sup.add(g2)
            elif g2 in load and g1 not in load:
                sup.add(g1)
        world = set(int(w) for w in self._ow_w)
        self._ow_support = frozenset(sup & world)
        self.support_exempt = sorted(self.m.geom(g).name or str(g) for g in self._ow_support)     # (not in track: track values are numeric)

    _SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

    def snapshot(self):
        st = np.zeros(mujoco.mj_stateSize(self.m, self._SPEC))
        mujoco.mj_getState(self.m, self.d, st, self._SPEC)
        return dict(st=st, weld={s: self.m.eq_data[i].copy() for s, i in self.weld_id.items()},
                    ctl=copy.deepcopy(self.ctl, {id(self.m): self.m}), k=self.k, paths={s: list(v) for s, v in self.paths.items()},
                    track=copy.deepcopy(self.track), acc=copy.deepcopy(self._acc), vprev=copy.deepcopy(self._vprev),
                    e_int=copy.deepcopy(self.e_int), wc=self.wc.state(), active_piece=getattr(self, "_active_piece", None), ow_support=getattr(self, "_ow_support", frozenset()),     # 11-17: the closed_chain piece being tracked (path stop)
                    logs=self._logs_state(), clock=copy.copy(getattr(self, "_clock", None)), grasped=self.grasped, world_plan=self.world_plan, world=self.world, q0=self.q0,          # 11-20 B4
                    **({} if self.base != "swerve" else dict(base=self.driver.state(), bmon=self.bmon.state())))

    _LOGS = ("stop_log", "path_log", "base_stop_log", "base_log")

    def _logs_state(self):
        """11-17: the four episode logs, copied (a family branch / interrupt restore must not leave the counterfactual runs' entries in the logs).  None = attribute absent."""
        return {k: (None if getattr(self, k, None) is None else copy.deepcopy(getattr(self, k))) for k in self._LOGS}

    def restore(self, sn):
        for s, i in self.weld_id.items():
            self.m.eq_data[i] = sn["weld"][s]
        mujoco.mj_setState(self.m, self.d, sn["st"], self._SPEC)
        self.wc.sync(self.d, sn.get("wc"))
        self.ctl = copy.deepcopy(sn["ctl"], {id(self.m): self.m})
        self.k, self.paths = sn["k"], {s: list(v) for s, v in sn["paths"].items()}
        self._clock = copy.copy(sn.get("clock"))
        self.track = copy.deepcopy(sn["track"])
        self._acc, self._vprev = copy.deepcopy(sn["acc"]), copy.deepcopy(sn["vprev"])
        self.e_int = copy.deepcopy(sn["e_int"])
        self._active_piece = sn.get("active_piece")
        self._ow_support = sn.get("ow_support", frozenset())                     # USER 11-17: the latched landing support belongs to the snapshot
        if "grasped" in sn:                                                      # 11-20 B4: the grasp state (a snapshot taken before the grasp restores the free episode)
            self.grasped, self.world_plan, self.world, self.q0 = sn["grasped"], sn["world_plan"], sn["world"], sn["q0"]
        for k, v in (sn.get("logs") or {}).items():       # 11-17
            if v is None:
                if k in self.__dict__:
                    del self.__dict__[k]
            else:
                setattr(self, k, copy.deepcopy(v))
        if self.base == "swerve":                        # swerve controller state (th_cmd, _wi, _v, yaw_nom, _sgn, _have_cmd ...), route clock, U-flag monitors
            self.driver.set_state(sn["base"])
            self.bmon.set_state(sn["bmon"])
        mujoco.mj_forward(self.m, self.d)

    def reset_track(self):
        self.track = dict(viol=None, tau_ratio=0.0, n_sat=0, Fz_max=0.0, twist_max=0.0, F_int_max=0.0, spill_ratio=0.0,
                          cup_tilt_max=0.0, obj_tilt_max=0.0, e_obj_mm=0.0, e_obj_deg=0.0, e_int_mm=0.0, e_int_deg=0.0,
                          path_ik_err_max=0.0, path_q_margin_min=PATH_NO_MARGIN, path_unreachable=0,
                          viol_all={}, qd_ratio_max=0.0, n_qd_over=0)     # 11-12 Stage 0a: recording only (viol_all = every U kind of the window; qd_* = joint speed vs MANUAL, NOT U)
        self.track["obj_world_clear_min"] = float("inf")           # USER 11-16 D9
        if getattr(self, "task", None) == "pot" and getattr(self, "lid", None) is not None:      # pot only: tray / box records keep their keys
            self.track.update(lid_slide_mm=0.0, lid_dz_mm=0.0, lid_tilt_deg=0.0)
        if getattr(self, "bmon", None) is not None:
            self.bmon.reset()
        if getattr(self, "ctl", None) is not None:          # 11-03 F2: FL-MPC fallback counters + true residuals (fl_log.py), same window as the track
            self.ctl.rec.reset()
            self.track.update(self.ctl.rec.scalars())

    # ---------------- motion ----------------
    def tcp(self, s):
        return self.d.site_xpos[self.site[s]].copy()

    def _add_path(self, s, t0, t1, delta=None, to=None):
        """continuation IK from the last commanded q; `to` = absolute TCP target (stored pose) instead of a delta."""
        pik = K.PoseIK(self.m, s)
        if self.base == "swerve":
            pik.ik.d.qpos[:] = self.d.qpos        # IK in the CURRENT base pose (the IK's own MjData sits at the XML pose; the base has moved / turned)
        q = self.q0[s].copy() if not self.paths[s] else self.paths[s][-1][2][-1].copy()
        p0, R0 = pik.ik.pose(q)
        delta = np.asarray(to, float) - p0 if to is not None else np.asarray(delta, float)
        wp, err = [q.copy()], 0.0
        e_max, mg_min = 0.0, pik.margin(q)[0]
        for i in range(1, 61):
            a = i / 60
            q, err = pik.solve(p0 + delta * a * a * (3 - 2 * a), R0, q, q_post=wp[0], k_post=0.1, iters=60, tol=1e-9)
            wp.append(q.copy())
            e_max, mg_min = max(e_max, float(err)), min(mg_min, pik.margin(q)[0])
        self.paths[s].append((t0, t1, wp))
        # 11-03 visibility: pose-IK miss of EVERY waypoint (not only the last) and the smallest joint-limit distance; a miss > PATH_IK_TOL is a counted event
        # in track["path_unreachable"] (NOT in U / viol: the reference is parked at a limit, the pose is not what the plan says).
        tr = self.track
        tr["path_ik_err_max"] = max(tr.get("path_ik_err_max", 0.0), e_max)
        tr["path_q_margin_min"] = min(tr.get("path_q_margin_min", PATH_NO_MARGIN), mg_min)
        if e_max > PATH_IK_TOL:
            tr["path_unreachable"] = tr.get("path_unreachable", 0) + 1
        self.path_log.append(dict(side=s, t0=round(float(t0), 3), err_last=float(err), err_max=e_max, margin_min=mg_min))
        return float(err)

    def wb_clock(self, t0, T, tau, r, update=False):
        """H5 path clock of a wb_track phase (executor.run_phases): the joint path registered over [t0, t0 + T] is read at t0 + tau, with tau running at
        rate r from now on (_cmd).  t0 None = clock off.  update=True returns False when the clock was cleared meanwhile (_trim: a stop or backup)."""
        if update and getattr(self, "_clock", None) is None:
            return False
        self._clock = None if t0 is None else dict(t0=float(t0), T=float(T), tau=float(tau), r=float(r), t_now=self.k * DT)
        if t0 is not None and self.base == "swerve":
            self.driver.track_clock(tau, r)
        return True

    def _cmd(self, s, t):
        c = getattr(self, "_clock", None)
        if c is not None and t >= c["t0"]:
            t = c["t0"] + min(max(c["tau"] + c["r"] * (t - c["t_now"]), 0.0), c["T"])
        return super()._cmd(s, t)

    def _add_joint_path(self, s, t0, t1, wp, margin=None, err=0.0):
        """11-05 (closed_chain): append PLANNED joint references wp ((n+1), 7) at the control period over [t0, t1]; no IK.  `margin` / `err` = the plan's smallest
        joint-limit distance [rad] and FK miss [m] over this move (recorded like _add_path's)."""
        self.paths[s].append((t0, t1, wp))
        tr = self.track
        if margin is not None:
            tr["path_q_margin_min"] = min(tr.get("path_q_margin_min", PATH_NO_MARGIN), float(margin))
            tr["path_ik_err_max"] = max(tr.get("path_ik_err_max", 0.0), float(err))
        self.path_log.append(dict(side=s, t0=round(float(t0), 3), err_last=float(err), err_max=float(err),
                                  margin_min=(float(margin) if margin is not None else PATH_NO_MARGIN), planned=True))

    def _coop_split(self, t):
        """claw errors -> (shared rigid object error u, internal parts e_int, joint shifts dq).  Encoders + FK only."""
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        L = (self.coop or COOP)["L"]
        lam = (self.coop or COOP)["lam"]
        p = {s: d.site_xpos[self.site[s]].copy() for s in SIDES}
        o = 0.5 * (p["left"] + p["right"])
        W = np.diag([1, 1, 1, L, L, L])
        J, ex, A = {}, {}, {}
        for s in SIDES:
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, self.site[s])
            J[s] = np.vstack([jp[:, self.dofs[s]], jr[:, self.dofs[s]]])
            ex[s] = J[s] @ (self._cmd(s, t) - d.qpos[self.addr[s]])
            r = p[s] - o
            sk = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            A[s] = np.block([[np.eye(3), -sk], [np.zeros((3, 3)), np.eye(3)]])
        u = np.linalg.lstsq(np.vstack([W @ A[s] for s in SIDES]), np.concatenate([W @ ex[s] for s in SIDES]), rcond=None)[0]
        e_int = {s: ex[s] - A[s] @ u for s in SIDES}
        dq = {s: J[s].T @ np.linalg.solve(J[s] @ J[s].T + lam * np.eye(6), e_int[s]) for s in SIDES}
        return u, e_int, dq

    def _step(self):
        """one control step; then the registered `step_hooks` (callables hook(ep), run in order AFTER the step; used by the probe to read the
        commanded torque and by baseline_ungated's monitor).  Replaces the former `ep._step = wrapper` monkeypatching."""
        self._step_core()
        for hook in self.step_hooks:
            hook(self)

    def _step_core(self):
        m, d, ctl = self.m, self.d, self.ctl
        t = self.k * DT
        welded = all(d.eq_active[self.weld_id[s]] for s in SIDES)
        dq = {s: np.zeros(7) for s in SIDES}
        if welded:
            u, e_int, dq_c = self._coop_split(t)
            tr = self.track
            tr["e_obj_mm"] = max(tr["e_obj_mm"], 1e3 * float(np.linalg.norm(u[:3])))
            tr["e_obj_deg"] = max(tr["e_obj_deg"], float(np.degrees(np.linalg.norm(u[3:]))))
            tr["e_int_mm"] = max(tr["e_int_mm"], 1e3 * max(float(np.linalg.norm(e_int[s][:3])) for s in SIDES))
            tr["e_int_deg"] = max(tr["e_int_deg"], float(np.degrees(max(np.linalg.norm(e_int[s][3:]) for s in SIDES))))
            if self.coop is not None:
                dq = {s: self.coop["gain"] * dq_c[s] for s in SIDES}
        ctl.qe_ref = np.stack([self._cmd("left", t + i * self.FDT) for i in range(self.NP + 1)]) - dq["left"]
        ctl.qi_ref = np.stack([self._cmd("right", t + i * self.FDT) for i in range(self.NP + 1)]) - dq["right"]
        # 11-17 (USER ruling "velocity reference in tracker"): the FL-MPC velocity reference over the horizon = d/dt of the position reference
        # (rad/s; control rate 1/DT = 200 Hz, horizon nodes spaced FDT = fl.DT; np.gradient = central difference, one-sided at the ends).  The reference is the
        # planned joint path (_cmd = piecewise-linear closed_chain / stop / Hermite waypoints), so this is its derivative.  The coop shift dq is constant over the
        # horizon and drops out.  A held reference (equal nodes) gives exactly 0.
        ctl.qe_vref = np.gradient(ctl.qe_ref, self.FDT, axis=0)
        ctl.qi_vref = np.gradient(ctl.qi_ref, self.FDT, axis=0)
        if self.ctl_kind == "coopimp" and ctl.on:
            ctl.ref_in = dict(qr={s: np.stack([self._cmd(s, t + j * 0.05) - dq[s] for j in (-1, 0, 1)]) for s in SIDES},
                              h_meas=np.concatenate([np.concatenate(self.claw_wrench(s)) for s in SIDES]),           # sim truth (weld constraint wrench)
                              tau_prev={"left": d.qfrc_applied[ctl.ld].copy(), "right": d.qfrc_applied[ctl.rd].copy()})   # joint torque of the last step (11-03 item 8)
            te, ti = ctl.tau(d)
            te, ti = np.clip(te, -self.tau_lim, self.tau_lim), np.clip(ti, -self.tau_lim, self.tau_lim)
            for k, v in ctl.log.items():
                self.track[k] = max(self.track.get(k, 0.0), float(v))
        else:
            te, ti = ctl.tau(d)
        if self.fc is not None:
            fc, out = self.fc, []
            for s, tau in (("left", te), ("right", ti)):
                qc = self._cmd(s, t) - dq[s]
                # 11-03 item 9: qc carries the coop shift dq, _cmd(t + DT) did not -> the old difference was v_ref + dq / DT (rad / s of a rad shift
                # over one 5 ms step: ~0.2 rad/s for dq = 1 mrad, 10 x v_s = 0.02), saturating tanh = a spurious +-f sign torque.  Commanded velocity = d/dt _cmd.
                vc = (self._cmd(s, t + DT) - self._cmd(s, t)) / DT
                e = qc - d.qpos[self.addr[s]]
                self.e_int[s] = np.clip(self.e_int[s] + e * DT, -fc["i_max"] / max(fc["ki"], 1e-9), fc["i_max"] / max(fc["ki"], 1e-9))
                add = fc["f"] * np.tanh(vc / fc["v_s"]) + fc["ki"] * self.e_int[s] + fc["kp"] * e
                out.append(np.clip(tau + add, -self.tau_lim, self.tau_lim))
            te, ti = out
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[ctl.ld] = te
        d.qfrc_applied[ctl.rd] = ti
        self.wc.tick(d)
        PS.step(m, d)
        self.k += 1
        r = max(float(np.max(np.abs(te) / self.tau_lim)), float(np.max(np.abs(ti) / self.tau_lim)))
        self.track["tau_ratio"] = max(self.track["tau_ratio"], r)
        self.track["n_sat"] += int(r >= 1.0 - 1e-6)
        self.track.update(ctl.rec.scalars())               # 11-03 F2 (logging only)
        qr = max(float(np.max(np.abs(d.qvel[ctl.ld]) / _QD_MAX)), float(np.max(np.abs(d.qvel[ctl.rd]) / _QD_MAX)))     # 11-12: reported only, NOT U
        self.track["qd_ratio_max"] = max(self.track["qd_ratio_max"], qr)
        self.track["n_qd_over"] += int(qr > 1.0)
        self._check(t, r)

    # ---------------- truth: claw wrench, U, R ----------------
    def claw_wrench(self, s):
        """wrench claw s applies to the object = its weld + its finger/gripper contacts on the object:
        (F world [N], T about the claw TCP, world [Nm])."""
        m, d = self.m, self.d
        i = self.weld_id[s]
        p = self.tcp(s)
        F, T = np.zeros(3), np.zeros(3)
        if d.eq_active[i]:
            f = np.zeros(d.nefc)
            sel = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == i)
            if sel.any():
                f[sel] = d.efc_force[sel]
                res = np.zeros(m.nv)
                mujoco.mj_mulJacTVec(m, d, res, f)
                da = m.jnt_dofadr[m.body_jntadr[self.obj]]
                F = res[da:da + 3].copy()
                T = d.xmat[self.obj].reshape(3, 3) @ res[da + 3:da + 6] + np.cross(d.xpos[self.obj] - p, F)   # free joint: body-local
        side_g = {g for g in self.grip_g if (m.body(m.geom_bodyid[g]).name or "").startswith(s)}
        cf = np.zeros(6)
        for k, c in enumerate(d.contact[:d.ncon]):
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in side_g and m.geom_bodyid[g2] == self.obj:
                sg = 1.0                                     # force on geom2 (the object) along the frame
            elif g2 in side_g and m.geom_bodyid[g1] == self.obj:
                sg = -1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, k, cf)
            Fc = sg * (c.frame.reshape(3, 3).T @ cf[:3])
            F = F + Fc
            T = T + np.cross(c.pos - p, Fc)
        return F, T

    def _viol(self, kind, t, **kw):
        det = None
        if self.track["viol"] is None or kind not in self.track["viol_all"]:
            det = dict(kind=kind, t=round(float(t), 3), **{k: (round(float(v), 4) if isinstance(v, (int, float, np.number)) else v) for k, v in kw.items()})
        if self.track["viol"] is None:
            self.track["viol"] = det
        va = self.track["viol_all"].get(kind)           # 11-12 B1: every kind, count + first detail (viol stays the first of any kind)
        if va is None:
            self.track["viol_all"][kind] = dict(n=1, t_first=det["t"], first=dict(det))
        else:
            va["n"] += 1

    def _check(self, t, r):
        m, d, tr = self.m, self.d, self.track
        if r >= 1.0 - 1e-6:
            self._viol("tau_sat", t, ratio=r)
        for s in SIDES:
            F, T = self.claw_wrench(s)
            tr["Fz_max"] = max(tr["Fz_max"], abs(float(F[2])))
            tw = float(np.linalg.norm(T))
            tr["twist_max"] = max(tr["twist_max"], tw)
            tr["F_int_max"] = max(tr.get("F_int_max", 0.0), abs(float(F[1])))          # along the grasp line (internal)
            if self.strict_claw and abs(F[2]) > self.F_cap:
                self._viol("claw_payload", t, side=s, Fz=float(F[2]))
        if self.grasped:                                                        # 11-20 B4: the load-state rows are armed once the object is held (a held start: always)
            tilt = _tilt_deg(d.xmat[self.obj].reshape(3, 3))
            tr["obj_tilt_max"] = max(tr["obj_tilt_max"], tilt)
            if tilt > U_TILT_OBJ:
                self._viol("obj_tilt", t, deg=tilt)
            if d.xpos[self.obj][2] < self.z_drop_ref - 0.01:
                self._viol("obj_drop", t)
            al = DT / (SPILL_TAU + DT)
            for j, b in enumerate(self.cups):
                v = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
                acc = (v[3:] - self._vprev[b]) / DT
                self._vprev[b] = v[3:].copy()
                self._acc[b] = (1 - al) * self._acc[b] + al * acc
                Rc = d.xmat[b].reshape(3, 3)
                ct = _tilt_deg(Rc)
                tr["cup_tilt_max"] = max(tr["cup_tilt_max"], ct)
                if ct > U_TILT_CUP:
                    self._viol("cup_tipped", t, cup=j, deg=ct)
                geff = self._acc[b] - np.array([0, 0, -OB.G])                      # specific force the liquid feels (world)
                gl = Rc.T @ geff                                                   # in the mug frame
                tanphi = float(np.hypot(gl[0], gl[1]) / max(gl[2], 1e-6))
                ratio = 0.5 * self.world.cup_D * tanphi / max(self.freeboard[j], 1e-6)
                if self.k > 10:                                                    # skip the filter warm-up
                    tr["spill_ratio"] = max(tr["spill_ratio"], ratio)
                    if ratio > 1.0:
                        self._viol("spill", t, cup=j, ratio=ratio)
                rel = d.xmat[self.obj].reshape(3, 3).T @ (d.xpos[b] - d.site_xpos[m.site("obj_ref").id])
                if abs(rel[0]) > self.world.tray_lx / 2 or abs(rel[1]) > self.world.tray_ly / 2 or rel[2] < -0.005:
                    self._viol("cup_off_tray", t, cup=j)
            if self.lid is not None:                                                # pot: the loose lid must stay put on the pot
                rel, ltilt = self._lid_rel()
                r0, t0_ = self.lid_rest
                slide, dz = float(np.linalg.norm(rel[:2] - r0[:2])), float(rel[2] - r0[2])
                tr["lid_slide_mm"] = max(tr["lid_slide_mm"], 1e3 * slide)
                tr["lid_dz_mm"] = max(tr["lid_dz_mm"], 1e3 * dz)
                tr["lid_tilt_deg"] = max(tr["lid_tilt_deg"], ltilt)
                if dz > LID_OFF_Z or ltilt > LID_TILT_DEG:
                    self._viol("lid_off", t, dz=dz, tilt=ltilt)
                elif slide > LID_SLIDE_M:
                    self._viol("lid_slide", t, slide=slide)
        for c in d.contact[:d.ncon]:
            if c.dist > -1e-3:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            a1, a2 = g1 in self.arm_g, g2 in self.arm_g
            if a1 and a2:                                                      # 11-03 item 5: left<->right arm contact is a collision (it exists now)
                if (m.body(m.geom_bodyid[g1]).name or "")[:4] != (m.body(m.geom_bodyid[g2]).name or "")[:4]:
                    self._viol("collision", t, arm=m.geom(g1).name, other=m.geom(g2).name)
                continue
            if a1 == a2:
                continue
            ga, go = (g1, g2) if a1 else (g2, g1)
            if ga in self.grip_g and m.geom_bodyid[go] == self.obj:
                continue                                                       # claw on the object's tab (the grasp)
            self._viol("collision", t, arm=m.geom(ga).name, other=m.geom(go).name or m.body(m.geom_bodyid[go]).name)
        if self.grasped:
            self._obj_world_check(t)
        if self.base == "swerve":                                               # task-gated base U flags (fixed-base U unchanged)
            ok = frozenset() if (self.driver.moving() and self.grasped) else frozenset(self.support_geoms.values())      # the load may rest on a counter while the base stands (and, before the grasp, always: it is not carried yet)
            self.bmon.step(d, t, self.base_flag, load_ok=ok)

    def in_R(self):
        m, d = self.m, self.d
        why = []
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.obj, v, 0)
        if np.linalg.norm(v[3:]) > R_SPEED:
            why.append("moving")
        if _tilt_deg(d.xmat[self.obj].reshape(3, 3)) > R_TILT_OBJ:
            why.append("obj_tilt")
        if self.goal_support:                                      # table-behind: at rest on the start counter (a refusal / set_down there) or on the goal support; the goal itself is checked separately
            from world_model.v2.backends.scenes import base_scene as BS
            sup = {m.geom("counter").id, m.geom(BS.goal_geom(self.goal_support)).id}
        else:
            sup = {m.geom("counter").id} | ({m.geom("shelf").id} if self.task == "box" and getattr(self.world, "shelf", False) else set())
        if not any((int(c.geom1) in sup and m.geom_bodyid[c.geom2] == self.obj) or
                   (int(c.geom2) in sup and m.geom_bodyid[c.geom1] == self.obj) for c in d.contact[:d.ncon]):
            why.append("not_supported")
        for b in self.cups:
            if _tilt_deg(d.xmat[b].reshape(3, 3)) > R_TILT_CUP:
                why.append("cup_tilt")
        if self.lid is not None:
            rel, ltilt = self._lid_rel()
            if float(np.linalg.norm(rel[:2] - self.lid_rest[0][:2])) > LID_SLIDE_M or rel[2] - self.lid_rest[0][2] > LID_OFF_Z or ltilt > LID_TILT_DEG:
                why.append("lid")
        if self.track["viol"]:
            why.append("U:" + self.track["viol"]["kind"])
        return not why, why

    def landed_safe(self):
        """USER 11-17 "welded = held, not safe": the SAFE-set test of a recovery landing = in_R() AND both welds released (the object rests on a support, the claws have let go).
        in_R is unchanged (the nominal end of "place" keeps using it).  -> (ok, why)"""
        ok, why = self.in_R()
        why = list(why)
        if any(self.d.eq_active[self.weld_id[s]] for s in SIDES):
            why.append("welded")
        return not why, why

    # ---------------- claw-load reading (11-17, read_then_retrace / boundary read) ----------------
    def _claw_read_once(self, rng, noise=True):
        """(load L [kg], worst-case noise bound nb [kg]) from the CURRENT step: probe.Probe.read's honest formula -- sum over both arms of Pz . (commanded qfrc_applied - bias), uniform
        +-TAU_NOISE per joint (ASSUMED, probe.TAU_NOISE), Pz = row of pinv(J^T) giving F_z.  Robot-side quantities only (encoders, commanded torque, own model); never sim truth."""
        from world_model.v2.backends.carry import probe as PR                      # late: probe imports carry
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        Fz, nb = 0.0, 0.0
        for s in SIDES:
            dofs = self.dofs[s]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, self.site[s])
            Pz = np.linalg.pinv(np.vstack([jp[:, dofs], jr[:, dofs]]).T)[2]
            r = d.qfrc_applied[dofs] - d.qfrc_bias[dofs]
            if noise:
                r = r + rng.uniform(-PR.TAU_NOISE, PR.TAU_NOISE, size=7)
            Fz += float(Pz @ r)
            nb += float(np.abs(Pz).sum()) * PR.TAU_NOISE
        return Fz / PR.G, nb / PR.G

    def read_claw_load(self, hold_s, n_read, noise=True):
        """steps a hold of hold_s seconds and reads the claw load over the LAST n_read control steps (mean) -> dict(y, nb, n, v_max, valid, why).  Writes nothing else.
        valid = finite and the object speed stayed <= R_SPEED over the read window (a moving object invalidates the quasi-static read, ASSUMED R_SPEED).
        `self.claw_reader` (callable(ep, n_read) -> (y, nb), default None) replaces the measurement for gates that inject a reading; the hold is stepped either way.
        The noise stream is seeded by (self.read_seed, step index): reproducible across family branches (ASSUMED: the worlds carry no seed of their own)."""
        steps = int(round(float(hold_s) / DT))
        n_read = max(1, min(int(n_read), steps))
        rng = np.random.default_rng([int(getattr(self, "read_seed", 0)), int(self.k)])
        da = int(self.m.jnt_dofadr[self.m.body_jntadr[self.obj]])
        ys, nbs, vmax = [], [], 0.0
        for i in range(steps):
            self._step()
            if i >= steps - n_read:
                if getattr(self, "claw_reader", None) is None:
                    y, nb = self._claw_read_once(rng, noise)
                    ys.append(y)
                    nbs.append(nb)
                vmax = max(vmax, float(np.linalg.norm(self.d.qvel[da:da + 3])))
        if getattr(self, "claw_reader", None) is not None:
            y, nb = self.claw_reader(self, n_read)
        else:
            y, nb = float(np.mean(ys)), float(np.mean(nbs))
        why = []
        if not (np.isfinite(y) and np.isfinite(nb)):
            why.append("non-finite reading")
        if vmax > R_SPEED:
            why.append(f"object speed {vmax:.4f} m/s > R_SPEED {R_SPEED} over the read window")
        return dict(y=float(y), nb=float(nb), n=int(n_read), v_max=vmax, valid=not why, why="; ".join(why))

    # ---------------- phases ----------------
    def run_phases(self, phases, branch=None):
        """phases: ("move", delta, T) both claws | ("to", key, T) both claws back to stored pose `key` | ("hold", T) | ("stop", T)
        | ("weld", on) | ("retreat", r, T).  branch(ep, t_rel) -> called every 0.25 s inside a move (snapshot hooks)."""
        EX = RG.executor(self.executor)      # the loop lives in executor/executor.py (one copy)
        EX.run_phases(self, phases, branch)

    def _trim(self, s, t):
        """cut the planned path at time t (a stop / backup replaces the rest of the plan): keep finished moves, freeze the
        command at its value at t."""
        q = self._cmd(s, t)
        self._clock = None                                             # a trimmed wb_track plan has no path clock any more
        self.paths[s] = [p for p in self.paths[s] if p[1] <= t] + [(t - 1e-9, t, [q.copy(), q.copy()])]

    # ---------------- swerve base (table-behind tasks) ----------------
    def base_flag(self, kind, t, **kw):
        """a base U flag (wheel_liftoff, base_world_contact, load_world_contact, route_unfinished): once per kind per window (reset_track), through _viol."""
        if kind not in self.bmon.flagged:
            self.bmon.flagged.add(kind)
            self.bmon.flagged_ever.add(kind)
            self._viol(kind, t, **kw)

    def mark_contents(self, label):
        """recording only (11-13): pose of the loose contents body (box world: the block; pot: the puck) at a key time -> self.contents_poses[label] = dict(t_s, xyz_world,
        quat_world, xyz_in_obj [object frame]).  No-op (returns None) when the scene has no `contents` body (tray worlds)."""
        try:
            b = self.m.body("contents").id
        except Exception:
            return None
        d = self.d                                  # xpos of the last step (no mj_forward here: recording must not touch the sim)
        rec = dict(t_s=float(self.k * DT), xyz_world=[float(v) for v in d.xpos[b]], quat_world=[float(v) for v in d.xquat[b]],
                   xyz_in_obj=[float(v) for v in d.xmat[self.obj].reshape(3, 3).T @ (d.xpos[b] - d.xpos[self.obj])])
        if not hasattr(self, "contents_poses"):
            self.contents_poses = {}
        self.contents_poses[label] = rec
        return rec

    def base_move(self, ref, branch=None):
        """run a base route while the arms hold their joint references (ASSUMED A4).  ref = {"route": [["line", d_m] | ["turn", deg] | ["shift", d_m: internal, left, yaw held], ...],
        "box": the admitted command box (core/base_box)}; line d along the robot's CURRENT +x, turn deg CCW.  branch(ep, t_rel) every 0.25 s, t_rel on the NOMINAL route timeline (11-22).  -> record dict (drive.BaseDriver.run: T_s = measured elapsed, T_nom_s = planned)."""
        if self.base != "swerve":
            raise ValueError("base_move needs CarryEpisode(base='swerve')")
        self.base_log = getattr(self, "base_log", [])
        out = self.driver.run(ref, branch)
        self.base_log.append(out)
        return out

    def base_track_start(self, refs, box):
        """H5: the base follows refs["base"] while the arms track their joint references (drive.BaseDriver.start_track).  The lift is not moved: its
        command must already equal refs["lift"] (recorded as lift_err_m)."""
        if self.base != "swerve":
            raise ValueError("base_track needs CarryEpisode(base='swerve')")
        self.base_log = getattr(self, "base_log", [])
        self._trk_lift = float(refs.get("lift", np.nan))
        self.driver.start_track(refs, box)

    def base_track_stop(self):
        out = self.driver.stop_track()
        out["lift_ref_m"] = self._trk_lift
        self.base_log.append(out)
        return out

    # ASSUMED (11-13 F2): base_stop tolerances / timeout (no measured base card yet)
    BASE_STOP_TOL_MPS = 2e-3       # ASSUMED m/s: base counts as at rest below this (commanded twist AND measured displacement rate)
    BASE_STOP_TOL_RADPS = 2e-3     # ASSUMED rad/s
    BASE_STOP_WIN_S = 0.1          # ASSUMED s: window of the measured-rate estimate
    BASE_STOP_MAX_S = 4.0          # ASSUMED s: give up (flag base_stop_timeout) after this long

    def base_stop(self, max_s=None):
        """base_stop recovery (11-13 F2): drop the rest of the route (driver.abort: the twist is rate-limited to 0 at the level's a / alpha), the arms keep
        their last command (paths trimmed at now), step until the base is at rest or max_s.  -> dict(T_s, at_rest, pose, v_mps, w_radps)."""
        if self.base != "swerve":
            raise ValueError("base_stop needs CarryEpisode(base='swerve')")
        max_s = self.BASE_STOP_MAX_S if max_s is None else float(max_s)
        t = self.k * DT
        for s_ in self.paths:
            self._trim(s_, t)
        self.driver.abort()
        sb, w = self.sb, int(round(self.BASE_STOP_WIN_S / DT))
        k0, p_prev, n = self.k, sb.pose(), 0
        v = om = np.inf
        at_rest = False
        while (self.k - k0) * DT < max_s:
            self._step()
            n += 1
            if n % w == 0:
                p = sb.pose()
                v = float(np.linalg.norm(p[:2] - p_prev[:2])) / (w * DT)
                om = abs(float((p[2] - p_prev[2] + np.pi) % (2 * np.pi) - np.pi)) / (w * DT)
                p_prev = p
                # the twist command sb._v is only updated while the driver is active; after the route has ended (driver inactive) sb.stop() decays the wheels but
                # leaves sb._v at its last value, so the command test never passed (2/2 end-of-route stops timed out, 11-17).  Inactive driver -> no command:
                # the measured motion alone decides. 
                cmd_ok = (not self.driver.active) or (
                    np.linalg.norm(sb._v[:2]) < self.BASE_STOP_TOL_MPS and abs(sb._v[2]) < self.BASE_STOP_TOL_RADPS)
                if v < self.BASE_STOP_TOL_MPS and om < self.BASE_STOP_TOL_RADPS and cmd_ok:
                    at_rest = True
                    break
        self.driver.active = False
        if at_rest:
            sb._v[:] = 0.0                  # 11-17: at rest and the driver is inactive: the stale twist command is cleared (sb.stop() leaves sb._v at its last value)
        if not at_rest:
            self.base_flag("base_stop_timeout", self.k * DT, max_s=max_s, v_mps=v, w_radps=om, tol="2 mm/s, 2 mrad/s, 4 s ASSUMED")
        out = dict(T_s=(self.k - k0) * DT, at_rest=bool(at_rest), pose=sb.pose().tolist(), v_mps=v, w_radps=om)
        self.base_stop_log = getattr(self, "base_stop_log", []) + [out]
        return out

    def body_delta(self, v):
        """a robot-frame displacement (x fwd, y left, z up) as a WORLD-frame vector at the current base heading (identity for the fixed base)."""
        v = np.asarray(v, float)
        if self.base != "swerve":
            return v
        yaw = self.sb.pose()[2]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

    def retreat_phase(self):
        """the let-go retreat phase of the claws at the START pose (probe refuse path): legacy ("retreat", r, T) or, under closed_chain, the planned one."""
        if self.planner == "closed_chain":
            self.closed_chain()
            return ("jretreat", "start")
        elif self.planner == "scripted":
            return ("retreat", RETREAT, 0.8)
        else:
            raise ValueError(f"planner {self.planner!r} is not one of {CARRY_PLANNERS}")

    def closed_chain(self):
        """the closed_chain plan for this episode's world / hold pose / a_plan (cached per process and on disk); raises PlanRefused if unreachable."""
        CCP = RG.planner_module("closed_chain")
        self.cc = CCP.plan_for_episode(self)               # a grasp plan: inputs_from_episode -> self.plan_inputs()
        return self.cc

    def segment_phases(self, seg):
        if self.planner == "closed_chain":
            CCP = RG.planner_module("closed_chain")
            cc = self.closed_chain()
            if seg != "release":
                self.last_accel = cc.accel_record(seg)
            return CCP.phases_for(seg)
        elif self.planner == "scripted":
            SP = RG.planner_module("scripted")      # the legacy plan lives in stack/planners/scripted.py (11-03)
            ph, acc = SP.segment_phases(self.task, seg, self.a_plan)
            if seg != "release":
                self.last_accel = acc                                       # 11-03 item 10: recorded next to a_plan
            return ph
        else:
            raise ValueError(f"planner {self.planner!r} is not one of {CARRY_PLANNERS}")

    def backup_phases(self, seg):
        if self.planner == "closed_chain":
            CCP = RG.planner_module("closed_chain")
            return CCP.backup_phases_for(seg, self.wp)
        elif self.planner == "scripted":
            SP = RG.planner_module("scripted")
            return SP.backup_phases(seg)
        else:
            raise ValueError(f"planner {self.planner!r} is not one of {CARRY_PLANNERS}")

    def store(self, seg):
        self.stored[f"start_{seg}"] = {s: self.tcp(s) for s in SIDES}

    def set_belief(self, m_hat, a_plan=None):
        """11-02 (probe.py): new nominal contents mass after a probe narrowed the belief; the payload feedforward follows it."""
        self.m_hat = float(m_hat)
        self.m_nom = float(self.truth0["empty_mass"] + self.m_hat)
        if a_plan is not None:
            self.a_plan = float(a_plan)
        self.ctl.mass = self.m_nom
        if isinstance(self.ctl, LeverCtl):
            c_c = self.spec_obj.contents.P.mean(0)
            self.ctl.c_rel_nom = (self.truth0["empty_mass"] * np.asarray(self.truth0["empty_com"]) + self.m_hat * c_c) / self.m_nom


# ---------------------------------------------------------------------------------------------------------------------------
def world_trial(world, tag, a_plan=E.A_NOM, branch_backups=True, ctl="lever", strict_claw=False, m_hat=None,
                fric_comp=PHYS_DEFAULT, coop=None, weld_solref=PHYS_DEFAULT, planner=None, wp=None, base="", goal_support=""):
    """m_hat: the robot's nominal contents mass (belief cell centre; None = the prior's centre)."""
    """nominal run of all segments in one world + the stored backup from branch points of each segment.  -> record for admit."""
    t0 = time.time()
    ep = CarryEpisode(world, a_plan=a_plan, ctl=ctl, strict_claw=strict_claw, m_hat=m_hat, fric_comp=fric_comp,
                      coop=coop, weld_solref=weld_solref, planner=planner, wp=wp, base=base, goal_support=goal_support)
    ep.run_phases([("hold", 0.4)])                            # load transfer, object still on the counter
    rec = dict(tag=tag, task=ep.task, theta=_theta(world), truth=_jsonable(ep.truth0), a_plan=a_plan, m_nom=ep.m_nom, ctl=ctl,
               strict_claw=strict_claw, fric_comp=ep.fc, coop=ep.coop, weld_solref=ep.weld_solref,
               physics=ep.physics_flags(), segments=[])
    return run_segments(ep, rec, branch_backups, t0)


def run_segments(ep, rec, branch_backups=True, t0=None, interrupt=None, certs=None, handles=None, part="all"):
    """the segment loop of world_trial on an existing episode (11-02: probe.py runs it after the probe, same episode).
    certs / handles (11-17, default None = the stored backups, no Rule 3 / 4): see stack/executor.run_segments (certs {step index: Rule 1 record}, handles {rule4, theta_0 ...}).
    part (11-20 B4): "all" (default, today's behaviour) | "pre" (only the pre-grasp base move + the grasp: segments of mode approach / grasp) | "carry" (every segment after them; the step indices of
    certs stay the plan's, executor step0).  A plan without a grasp step has no pre segments: "pre" runs nothing, "carry" = "all"."""
    EX = RG.executor(getattr(ep, "executor", None))
    ScriptedPlanner = RG.planner_module("scripted").ScriptedPlanner
    from world_model.v2.core.types import SkillCall
    if part not in ("all", "pre", "carry"):
        raise ValueError(f"part must be all | pre | carry, got {part!r}")
    planner = getattr(ep, "planner", None)
    if planner == "closed_chain":
        from types import SimpleNamespace
        ClosedChainPlanner = RG.planner_module("closed_chain").ClosedChainPlanner
        plan = ClosedChainPlanner().plan(None, SkillCall("carry_task", dict(task=ep.task, a_plan=ep.a_plan)), SimpleNamespace(episode=ep))
        rec.setdefault("planner", dict(name="closed_chain", **{k: plan.provenance[k] for k in ("key", "summary")},
                                       **({"wp": ep.wp.key_data()} if getattr(ep, "wp", None) is not None else {})))
    elif planner == "scripted":
        plan = ScriptedPlanner().plan(None, SkillCall("carry_task", dict(task=ep.task, a_plan=ep.a_plan)), None)
        rec.setdefault("planner", dict(name="scripted"))
    else:
        raise ValueError(f"episode planner {planner!r} is not one of {CARRY_PLANNERS}")
    n_pre = sum(1 for sg in plan.segments if sg.mode in EX.PRE_GRASP_MODES)
    kw = {}
    if part == "pre":
        kw = dict(step0=0, step1=n_pre)
    elif part == "carry":
        kw = dict(step0=n_pre)
    return EX.run_segments(ep, plan, rec, branch_backups, t0, interrupt=interrupt, certs=certs, handles=handles, **kw)


def _theta(world):
    if isinstance(world, SC.TrayWorld):
        xy, f = world.layout()
        return dict(n_cups=world.n_cups, cup_xy=[list(map(float, q)) for q in xy], fills_kg=[float(x) for x in f], cup_mu=world.cup_mu)
    if isinstance(world, SC.PotWorld):
        return dict(puck_kg=world.puck_kg, puck_uw=list(map(float, world.puck_uw)), lid_mu_scale=world.lid_mu_scale, mu_scale=world.mu_scale, handle_len=world.handle_len)
    return dict(contents_kg=world.contents_kg, contents_xy=list(world.contents_xy), contents_mu=world.contents_mu)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("tray", "box", "pot"), default="tray")
    ap.add_argument("--n-cups", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--contents-kg", type=float, default=1.0)
    ap.add_argument("--no-branch", action="store_true")
    ap.add_argument("--ctl", choices=("lever", "share"), default="lever")
    a = ap.parse_args(argv)
    if a.task == "tray":
        w = SC.sample_tray_world(a.n_cups, np.random.default_rng(a.seed))
    elif a.task == "pot":
        w = SC.PotWorld(puck_kg=a.contents_kg)
    else:
        w = SC.BoxWorld(contents_kg=a.contents_kg)
    r = world_trial(w, f"{a.task}_s{a.seed}", branch_backups=not a.no_branch, ctl=a.ctl)
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
