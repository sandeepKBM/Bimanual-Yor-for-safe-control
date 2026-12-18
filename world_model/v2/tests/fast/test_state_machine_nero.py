"""PickSkill state machine for arms=nero against a MOCKED sim (no MuJoCo model, no controller): the NYU gripper semantics (opening fraction, jaw gap from the hinge angle),
the joint-leg follower, the settled-gap close rule, NO_GRASP / SLIP, recovery to READY, the two-arm squeeze, and the fixes to the first nero smoke (open fraction, gap,
arm-row limits at call time, READY margin, HOLD_MIN_H)."""
import types

import numpy as np
import pytest

from world_model.v2.backends.house import arms as AR
from world_model.v2.core.config import override
from world_model.v2.executor.house.pick import skill as SK
from world_model.v2.planners.house.pick.nero_plan import NeroWaypoints
from world_model.v2.robots.nero_arm import gripper as G
from world_model.v2.robots.nero_arm import nyu_gripper as NG

TICK = SK.TICK


@pytest.fixture(autouse=True)
def _nero_arms():
    with override(arms="nero"):
        yield


class _Ident:
    def __getitem__(self, i):
        return i


class _Range:
    def __getitem__(self, i):
        return np.array([-3.0, 3.0])


class NModel:
    def __init__(self):
        self.names = {}
        self.jnt_range = _Range()

    def _id(self, n):
        return self.names.setdefault(n, 20 + len(self.names))

    def joint(self, n):
        return types.SimpleNamespace(id=self._id("j" + n))

    def actuator(self, n):
        return types.SimpleNamespace(id=self._id("a" + n))

    def site(self, n):
        return types.SimpleNamespace(id=self._id("s" + n))

    @property
    def jnt_qposadr(self):
        return _Ident()


class NCtl:
    lq, rq = np.arange(0, 7), np.arange(7, 14)
    ld, rd = lq, rq

    def __init__(self):
        self.ref = [np.zeros(7), np.zeros(7)]

    def set_ref(self, qL, qR):
        self.ref = [qL.copy(), qR.copy()]


READY = {"left": np.full(7, 0.1), "right": np.full(7, -0.1)}


def _theta_block(width):
    """hinge angle at which the pad-to-pad gap at the TCP equals `width` (None: the jaws close fully)."""
    if width <= G.jaw_gap_m(NG.THETA_MAX_RAD):
        return NG.THETA_MAX_RAD
    from scipy.optimize import brentq
    return brentq(lambda t: G.jaw_gap_m(t) - width, 0.0, NG.THETA_MAX_RAD)


class NSim:
    """nero fake: arm joints follow the references exactly, the gripper nut follows its ctrl with a first-order lag until the jaws meet an object of `obj_width`."""
    LAG = 0.25

    def __init__(self, obj_width=0.05, drop_at=None):
        self.m = NModel()
        self.d = types.SimpleNamespace(qpos=np.zeros(96), ctrl=np.zeros(96), ncon=0, qvel=np.zeros(96), site_xpos=np.zeros((96, 3)))
        self.ctl = NCtl()
        self.of = types.SimpleNamespace(qL=READY["left"].copy(), qR=READY["right"].copy())
        self.rig = types.SimpleNamespace(info=dict(ready_q={k: list(v) for k, v in READY.items()}))
        self.t = 0.0
        self.obj_width = obj_width
        self.drop_at = drop_at                       # sim time at which the object vanishes (a drop)
        self.house_geom, self.robot_geom = np.zeros(1, bool), np.zeros(1, bool)
        self.th = {"left": 0.0, "right": 0.0}
        self.d.qpos[self.ctl.lq], self.d.qpos[self.ctl.rq] = self.of.qL, self.of.qR
        for s in ("left", "right"):
            self.d.site_xpos[self.m.site(f"{s}_arm_ee_grasp").id] = (0.5, 0.2 if s == "left" else -0.2, 0.9)

    def phys(self):
        self.d.qpos[self.ctl.lq], self.d.qpos[self.ctl.rq] = self.ctl.ref
        w = self.obj_width if (self.drop_at is None or self.t < self.drop_at) else 0.0
        for s in ("left", "right"):
            m = self.m
            u = self.d.ctrl[m.actuator(f"{s}_arm_gripper_pos").id]                 # nut ctrl [m], 0 = open
            th_cmd = float(np.polyval(np.asarray(NG.THETA_POLY)[::-1], u))
            self.th[s] += self.LAG * (th_cmd - self.th[s])
            th = min(self.th[s], _theta_block(w)) if w > 0 else self.th[s]
            self.d.qpos[m.joint(f"{s}_arm_gripper_joint1").id] = th
            self.d.qpos[m.joint(f"{s}_arm_gripper_joint2").id] = th
        self.t += TICK


def _path(q0, q1, n=6):
    return [q0 + (q1 - q0) * i / n for i in range(n + 1)]


def make_nwp(mode, arms, width=0.055):
    plan = types.SimpleNamespace(q={}, grasp=dict(label="fake"))
    transit, approach, lift, qg = {}, {}, {}, {}
    for s in arms:
        q_r = READY[s]
        q_pre, q_g, q_l = q_r + 0.3, q_r + 0.4, q_r + 0.45
        plan.q[s] = dict(pregrasp=q_pre, grasp=q_g, lift=q_l)
        transit[s], approach[s], lift[s], qg[s] = _path(q_r, q_pre), _path(q_pre, q_g), _path(q_g, q_l), q_g
    return NeroWaypoints(mode=mode, arms=tuple(arms), plan=plan, transit=transit, approach=approach, q_grasp=qg, lift=lift, width=width, squeeze=mode == "bimanual")


def run(sim, sk, n=4000, until=("HOLD", "FAILED", "DONE_RELEASED")):
    states = [sk.state]
    for _ in range(n):
        sk.step(sim)
        sim.phys()
        if sk.state != states[-1]:
            states.append(sk.state)
        if sk.state in until and (sk.state != "HOLD" or sk.done):
            break
    return states


# ---------------------------------------------------------------------------------------------- the fixes of the first nero smoke
def test_open_means_the_gripper_is_open_not_3_percent():
    """fq starts at the arm row's opening FRACTION (1.0), not the Piper 0.035 m: the actuator ctrl is the open one (nut 0)."""
    sim = NSim()
    sk = SK.PickSkill(sim, make_nwp("single", ("left",)))
    assert sk.fq["left"] == G.OPEN_FRAC == 1.0
    sk.step(sim)
    assert sim.d.ctrl[sim.m.actuator("left_arm_gripper_pos").id] == pytest.approx(0.0)
    assert G.open_frac_to_ctrl(sk._open_amt()) == pytest.approx(0.0)


def test_gap_is_the_jaw_gap_of_the_hinge_angle_not_zero():
    sim = NSim()
    sk = SK.PickSkill(sim, make_nwp("single", ("left",)))
    for th in (0.0, 0.3, float(NG.THETA_MAX_RAD)):
        sim.d.qpos[sim.m.joint("left_arm_gripper_joint1").id] = th
        sim.d.qpos[sim.m.joint("left_arm_gripper_joint2").id] = th
        assert sk.gap("left") == pytest.approx(G.jaw_gap_m(th))
    sim.d.qpos[sim.m.joint("left_arm_gripper_joint1").id] = 0.0
    sim.d.qpos[sim.m.joint("left_arm_gripper_joint2").id] = 0.0
    assert sk.gap("left") == pytest.approx(AR.arm_desc("nero").jaw_open_m) and sk.gap("left") > 0.05


# ---------------------------------------------------------------------------------------------- the sequence
def test_single_arm_sequence_follows_the_legs_and_holds():
    sim = NSim(obj_width=0.055)
    sk = SK.PickSkill(sim, make_nwp("single", ("left",)))
    states = run(sim, sk)
    assert states == ["TRANSIT", "APPROACH", "CLOSE", "LIFT", "HOLD"], (states, sk.fail)
    assert sk.done and sk.fail is None
    assert abs(sk.gap_closed - 0.055) < 0.004                          # stalled on the object, judged settled
    assert np.allclose(sk.qref["left"], make_nwp("single", ("left",)).lift["left"][-1], atol=1e-6)
    assert np.allclose(sim.ctl.ref[1], READY["right"])                  # the idle arm's reference stays where it was


def test_the_integral_trim_reaches_the_controller_in_close_and_hold():
    """CLOSE and HOLD hold qref (no leg writes it): the controller reference must still be qref + trim there, every tick."""
    sim = NSim(obj_width=0.055)
    sk = SK.PickSkill(sim, make_nwp("single", ("left",)))
    seen = set()
    for _ in range(4000):
        sk.step(sim)
        if sk.state in ("CLOSE", "HOLD"):
            sk._trim["left"][:] = 0.01 + 0.001 * np.arange(7)         # a trim the integrator would have built up
            sk.step(sim)
            if sk.state in ("CLOSE", "HOLD"):
                seen.add(sk.state)
                assert np.allclose(sim.ctl.ref[0], sk.qref["left"] + sk._trim["left"], atol=1e-12), (sk.state, sim.ctl.ref[0] - sk.qref["left"])
        sim.phys()
        if sk.state == "HOLD" and "HOLD" in seen:
            break
    assert seen == {"CLOSE", "HOLD"}, seen


def test_closing_on_nothing_is_no_grasp_and_recovers_to_ready():
    sim = NSim(obj_width=0.0)
    sk = SK.PickSkill(sim, make_nwp("single", ("right",)))
    states = run(sim, sk, until=("FAILED", "DONE_RELEASED"))
    assert "LIFT" not in states, states
    assert states[-3:] == ["RELEASE", "RETREAT", "FAILED"] and sk.fail[0] == "NO_GRASP", (states, sk.fail)
    assert np.allclose(sk.qref["right"], READY["right"], atol=1e-6)
    assert sim.d.ctrl[sim.m.actuator("right_arm_gripper_pos").id] == pytest.approx(0.0, abs=1e-6)     # re-opened


def test_drop_during_hold_is_slip():
    sim = NSim(obj_width=0.055, drop_at=None)
    sk = SK.PickSkill(sim, make_nwp("single", ("left",)))
    states = [sk.state]
    for _ in range(4000):
        sk.step(sim)
        sim.phys()
        if sk.state == "HOLD" and sim.drop_at is None:
            sim.drop_at = sim.t + 0.3
        if sk.state != states[-1]:
            states.append(sk.state)
        if sk.state == "FAILED":
            break
    assert states[-1] == "FAILED" and sk.fail[0] == "SLIP" and "RELEASE" in states, (states, sk.fail)


def test_squeeze_sequence_both_arms_lock_step():
    sim = NSim(obj_width=0.0)
    sk = SK.PickSkill(sim, make_nwp("bimanual", ("left", "right")))
    states = run(sim, sk)
    assert states == ["TRANSIT", "APPROACH", "SQUEEZE", "LIFT", "HOLD"], (states, sk.fail)
    assert sk.done and sk.fail is None
    # both gripper actuators stayed closed (jaws closed, fingertips on the faces)
    for s in ("left", "right"):
        assert sim.d.ctrl[sim.m.actuator(f"{s}_arm_gripper_pos").id] == pytest.approx(NG.NUT_TRAVEL_M)


def test_cancel_in_approach_releases_and_retreats():
    sim = NSim(obj_width=0.055)
    sk = SK.PickSkill(sim, make_nwp("single", ("left",)))
    for _ in range(4000):
        sk.step(sim)
        sim.phys()
        if sk.state == "APPROACH":
            break
    sk.cancel()
    states = run(sim, sk, until=("FAILED", "DONE_RELEASED"))
    assert states[-1] == "DONE_RELEASED" and "RETREAT" in states, states
    assert np.allclose(sk.qref["left"], READY["left"], atol=1e-6)


# ---------------------------------------------------------------------------------------------- the limits come from the arm row at call time
def test_arm_row_limits_reach_assign_and_grasp3_at_call_time():
    from world_model.v2.checks.house.checkers import grasp3
    from world_model.v2.checks.house.pick import assign as A
    old = (A.GRIPPER_OPEN_M, A.SINGLE_MAX_WIDTH_M, A.SINGLE_MAX_KG, A.FINGER_FORCE_N)
    try:
        arm = AR.arm_desc("nero")
        AR.apply_pick_limits(arm)
        assert A.FINGER_FORCE_N == pytest.approx(arm.gripper_force_n) and A.GRIPPER_OPEN_M == pytest.approx(arm.jaw_open_m)
        assert A.SINGLE_MAX_KG == pytest.approx(arm.payload_kg)
        # grasp3 reads A.* when it is called (no import-time copy): its default squeeze force and payload follow
        cand = grasp3.generate_candidates((0.05, 0.05, 0.1), None, None, None, None)[0]
        g_nero, _ = grasp3.grip_gauge(cand, 0.2, np.zeros((1, 3)), np.zeros((1, 3)), 0.5)
        g_20, _ = grasp3.grip_gauge(cand, 0.2, np.zeros((1, 3)), np.zeros((1, 3)), 0.5, fgrip=20.0)
        assert g_nero[0] < g_20[0]
        assert grasp3._payload_margin(cand, 1.0, np.zeros(3)) == pytest.approx(1.0 - 1.0 / arm.payload_kg) or cand.arms == 2
    finally:
        A.GRIPPER_OPEN_M, A.SINGLE_MAX_WIDTH_M, A.SINGLE_MAX_KG, A.FINGER_FORCE_N = old


def test_piper_limits_are_unchanged_and_restored_after_nero():
    from world_model.v2.checks.house.pick import assign as A
    AR.apply_pick_limits(AR.arm_desc("nero"))
    AR.apply_pick_limits(AR.arm_desc("piper"))          # a Piper scene built after a nero one in the same process
    assert (A.GRIPPER_OPEN_M, A.FINGER_FORCE_N, A.SINGLE_MAX_KG) == (0.070, 20.0, 0.75)


def test_hold_min_h_is_read_from_nero_ik():
    from world_model.v2.backends.house.teleop import scene as SC
    from world_model.v2.nero import ik as NIK
    assert SC.HOLD_MIN_H is NIK.HOLD_MIN_H or SC.HOLD_MIN_H == NIK.HOLD_MIN_H


def test_ready_pose_joint_margin_at_least_the_planners_minimum():
    """the nero READY joint vectors (stored when the sim is built) keep >= PickCfg.joint_margin_min_rad from every joint limit; checked on the card the builder reads."""
    from world_model.v2.backends.house.pick import props as PP
    from world_model.v2.planners.pick_grasp import PickCfg
    assert PP.READY_JOINT_MARGIN_MIN_RAD >= PickCfg().joint_margin_min_rad  # the sim-built margin itself is asserted in tests/sim/test_pick_nero.py


def _arrive8(sk, tol, gate):
    sk._settle = 0
    out = False
    for _ in range(8):
        out = sk._arrived(tol, gate=gate)
    return out


def test_leg_ends_are_gated_by_the_next_phase_box_of_each_arms_own_card():
    """the end of the transit / approach (-> approach box) and of the lift (-> lift-pose box) need every joint inside min(scalar tolerance, that arm's phase box); the scalar rule alone lets a joint through."""
    sim = NSim(obj_width=0.055)
    sk = SK.PickSkill(sim, make_nwp("single", ("left",)))
    g = sk._gate("approach")["left"]
    assert g is not None and g.shape == (7,) and np.all(g > 0)
    assert sk.info["entry_gates"]["approach"]["left"] == [round(float(x), 5) for x in g]
    assert sk._gate("lift_pose")["left"].shape == (7,)
    lim = np.minimum(SK.SETTLE_TOL, g)
    sim.d.qpos[sim.ctl.lq] = sk.qref["left"] + 0.5 * lim
    assert _arrive8(sk, SK.SETTLE_TOL, sk._gate("approach"))
    j = int(np.argmin(g))
    assert g[j] < SK.SETTLE_TOL, "the left card's approach box is expected to be tighter than the scalar tolerance on some joint"
    err = 0.5 * lim
    err[j] = 0.5 * (g[j] + SK.SETTLE_TOL)             # inside the scalar tolerance, outside this joint's box
    sim.d.qpos[sim.ctl.lq] = sk.qref["left"] + err
    assert not _arrive8(sk, SK.SETTLE_TOL, sk._gate("approach"))
    assert _arrive8(sk, SK.SETTLE_TOL, None)           # the scalar rule alone would have admitted it
