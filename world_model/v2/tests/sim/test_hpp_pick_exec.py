"""H2 executor: the whole-body transit of PickSkill (base twist + lift rate + arm reference on one path clock, through a shield, sim.tick at 50 Hz).  No HPP env: the whole-body path is synthetic.
Checks: the base and lift reach the path end and the skill leaves TRANSIT for APPROACH; a shield that keeps altering the command ends the skill with SHIELD_STOP and the base stops;
the operator's own command is not touched while no whole-body transit runs."""
import dataclasses

import numpy as np
import pytest

from world_model.v2.core.config import override


@pytest.fixture(autouse=True)
def _nero():
    with override(arms="nero"):
        yield


def _build():
    if True:
        from world_model.v2.backends.house.teleop import sim as S
        from world_model.v2.executor.house.pick import skill as SK
        from world_model.v2.executor.house.pick import session as SE
        from world_model.v2.planners.house.pick import nero_plan as NP
        sim = S.TeleopSim("h5", with_people=False, task="pick", pick_props="default", pick_table="off", seed=0)
        sim.teleport_standoff("worktop")
        for _ in range(25):
            sim.tick(S.Cmd())
        return S, SK, SE, NP, sim


def _wp(NP, sim, dx, dy, dyaw, dh, n=21):
    pose = np.asarray(sim.ctrl_pose(), float)
    t = np.linspace(0.0, 1.0, n)
    base = np.stack([pose[0] + dx * t, pose[1] + dy * t, pose[2] + dyaw * t], 1)
    lift = sim.lift_actual() + dh * t
    q = np.array([sim.d.qpos[sim.m.joint(f"right_arm_joint{i}").qposadr[0]] for i in range(1, 8)])
    arm = [q.copy() for _ in range(n)]
    leg = [q.copy(), q.copy()]
    wb = NP.WholeBody(base=base, lift=lift, info={})
    return NP.NeroWaypoints(mode="single", arms=("right",), plan=None, transit={"right": arm}, approach={"right": leg}, q_grasp={"right": q.copy()}, lift={"right": leg}, width=0.05,
                            squeeze=False, wb=wb)


def _drive(S, SK, sim, skill, shield=None, max_s=60.0, stop_states=("APPROACH", "FAILED")):
    t0 = sim.t
    n_alt = 0
    while sim.t - t0 < max_s and skill.state not in stop_states:
        skill.step(sim)
        cmd = S.Cmd()
        if skill.state == "TRANSIT" and skill._wbs is not None:
            cmd = dataclasses.replace(cmd, twist=np.array(skill.motion["twist"], float), lift_v=float(skill.motion["lift_v"]))
        safe, info = (cmd, {}) if shield is None else shield(cmd)
        if skill.state == "TRANSIT":
            skill.note_shield(cmd, safe, info)
            n_alt += int(np.linalg.norm(np.asarray(safe.twist) - np.asarray(cmd.twist)) > 1e-6)
        sim.tick(safe)
    return n_alt


def test_whole_body_transit_reaches_the_path_end():
    S, SK, SE, NP, sim = _build()
    p0 = np.asarray(sim.ctrl_pose(), float)
    h0 = sim.lift_actual()
    wp = _wp(NP, sim, 0.25, -0.15, 0.4, 0.06)
    sk = SK.PickSkill(sim, wp)
    _drive(S, SK, sim, sk)
    assert sk.state == "APPROACH", (sk.state, sk.fail)
    p1 = np.asarray(sim.ctrl_pose(), float)
    assert np.hypot(*(p1[:2] - (p0[:2] + [0.25, -0.15]))) < SK.WB_END_POS_M + 1e-3
    assert abs(np.arctan2(np.sin(p1[2] - p0[2] - 0.4), np.cos(p1[2] - p0[2] - 0.4))) < SK.WB_END_YAW_RAD + 1e-3
    assert abs(sim.lift_actual() - (h0 + 0.06)) < SK.WB_END_LIFT_M + 1e-3
    assert abs(sk.info["base_moved_m"] - np.hypot(0.25, 0.15)) < 0.02
    print("tracking max", sk.info["wb_track_max"], "plan duration", sk.info["wb_plan_duration_s"])
    assert sk.info["wb_track_max"]["pos_m"] < 0.05                           # the clock holds when the base lags: the reference never runs far ahead


def test_shield_that_keeps_altering_the_command_stops_the_skill():
    S, SK, SE, NP, sim = _build()
    wp = _wp(NP, sim, 0.5, 0.0, 0.0, 0.0)
    sk = SK.PickSkill(sim, wp)

    def shield(cmd):
        return dataclasses.replace(cmd, twist=np.zeros(3)), {"label": "test_block", "intervention_norm": 1.0}
    n = _drive(S, SK, sim, sk, shield=shield)
    assert sk.state == "FAILED" and sk.fail[0] == "SHIELD_STOP", (sk.state, sk.fail)
    assert n >= SK.SHIELD_STOP_TICKS and sk.info["shield"]["label"] == "test_block"
    p = np.asarray(sim.ctrl_pose(), float)
    for _ in range(30):
        sim.tick(S.Cmd())
    assert float(np.hypot(*sim.base.v[:2])) < 1e-3                          # nothing drives the base after the stop


def test_session_motion_cmd_is_a_noop_without_a_whole_body_transit():
    S, SK, SE, NP, sim = _build()
    ps = SE.PickSession(planner="rule", backend="mock", mock_labels={})
    c = S.Cmd(twist=np.array([0.1, 0.0, 0.0]))
    assert ps.motion_cmd(c) is c
    ps.close()
